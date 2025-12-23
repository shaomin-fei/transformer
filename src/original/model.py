import torch
import torch.nn as nn
import math

class InputEmbeddings(nn.Module):
    def __init__(self, d_model:int, vocab_size:int):
        super().__init__()
        self.d_model=d_model
        self.vocab_size=vocab_size
        self.embedding=nn.Embedding(vocab_size, d_model)

    def forward(self,x):
        return self.embedding(x)*math.sqrt(self.d_model)


class PositionalEncoding(nn.Module):
    def __init__(self,d_model:int, seq_len:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.seq_len=seq_len
        self.dropout=nn.Dropout(dropout)
        # create a matrix of shape (seq_len, d_model)
        pe=torch.zeros(seq_len, d_model)
        # create a vector of shape(seq_len, 1)
        position=torch.arange(0,seq_len).unsqueeze(1)
        # the original position encoding formula is:
        # PE(pos, 2i) = sin(pos / (10000^(2i/d_model)))
        # PE(pos, 2i+1) = cos(pos / (10000^(2i/d_model)))
        # the reason we use log is, the 10000^(2i/d_model) is too large, or too small
        # so we use log to make it more manageable
        # a^b = exp(b*log(a))
        div_term=torch.exp(torch.arange(0,d_model,2).float()*-(math.log(10000.0)/d_model))
        pe[:,0::2]=torch.sin(position*div_term)
        pe[:,1::2]=torch.cos(position*div_term)
        pe=pe.unsqueeze(0) #(1, seq_len, d_model), expand the dimension because the input normally has batch dimension
        self.register_buffer('pe',pe,persistent=False) # it's not a parameter, will not be updated during training

       # x is the shape of (batch_size, seq_len, d_model), pe is the shape of (1, seq_len, d_model)
    def forward(self,x):
        #(batch_size, seq_len, d_model), 
        #actually we don't need to call requires_grad_(False) because it's regsitered as a buffer, but adding it here to keep consistency with the video
        x=x+self.pe[:,:x.shape[1],:].requires_grad_(False) 
        return self.dropout(x)
        

class LayerNormalization(nn.Module):
    def __init__(self,eps:float=1e-6):
        super().__init__()
        self.eps=eps
        self.alpha=nn.Parameter(torch.ones(1)) # multiple
        self.bias=nn.Parameter(torch.zeros(1)) # add

    def forward(self, x):
        mean=x.mean(dim=-1,keepdim=True)
        std=x.var(dim=-1,keepdim=True)
        return self.alpha*(x-mean)/torch.sqrt(std+self.eps)+self.bias

class FeedForwardBlock(nn.Module):
    def __init__(self,d_model:int,d_ff:int,dropout:float):
        super().__init__()
        self.linear_1=nn.Linear(d_model, d_ff)
        self.linear_2=nn.Linear(d_ff, d_model)
        self.dropout=nn.Dropout(dropout)
    def forward(self,x):
        return self.linear_2(self.dropout(torch.relu(self.linear_1(x))) )

class MultiHeadAttentionBlock(nn.Module):
    def __init__(self,d_model:int,num_head:int,dropout:float):
        super().__init__()
        self.d_model=d_model
        self.num_head=num_head
        assert d_model%num_head==0, "d_model must be divisible by num_head"
        self.d_k=d_model//num_head
        self.w_q=nn.Linear(d_model, d_model)
        self.w_k=nn.Linear(d_model, d_model)
        self.w_v=nn.Linear(d_model,d_model)

        self.w_o=nn.Linear(d_model,d_model)
        self.dropout=nn.Dropout(dropout)

    @staticmethod
    def attention(query,key,value,mask,dropout:nn.Dropout):
        d_k=query.shape[-1]
        attention_scores=torch.matmul(query, key.transpose(-2,-1))/math.sqrt(d_k)
        if mask is not None:
            attention_scores.masked_fill(mask==0,-1e9)
        attention_scores=attention_scores.softmax(dim=-1) # (batch_size, h, seq_len, seq_len)
        if dropout is not None:
            # Dropout on attention weights after softmax:
            # - Regularization: Prevents overfitting to specific attention patterns
            # - Forces model to learn more robust attention distributions
            # - The original paper mentions dropout (rate 0.1) but doesn't explicitly detail
            #   every location; applying it to attention weights is a common implementation practice
            # - Note: Dropout is applied to probabilities (after softmax), not logits (before softmax)
            attention_scores=dropout(attention_scores)
        return (attention_scores@value) , attention_scores

    def forward(self,q,k,v,mask=None):
        query=self.w_q(q) # (batch_size,seq_len,d_model) --> (batch_size,seq_len,d_model)
        key=self.w_k(k) # (batch_size,seq_len,d_model) --> (batch_size,seq_len,d_model)
        value=self.w_v(v) # (batch_size,seq_len,d_model) --> (batch_size,seq_len,d_model)
        # (batch_size,seq_len,d_model) --> (batch_size,seq_len,num_head, d_k) --> (batch_size,num_head,seq_len,d_k)
        query=query.view(query.shape[0],query.shape[1],self.num_head,self.d_k).transpose(1,2)
        key=key.view(key.shape[0],key.shape[1],self.num_head,self.d_k).transpose(1,2)
        value=value.view(value.shape[0],value.shape[1],self.num_head, self.d_k).transpose(1,2)

        # x is (batch_size, num_head, seq_len, d_k)
        x, attention_scores=MultiHeadAttentionBlock.attention(query,key,value,mask,self.dropout)
        x=x.transpose(1,2).contiguous().view(x.shape[0], -1, self.num_head*self.d_k)
        return self.w_o(x)

class ResidualConnection(nn.Module):
    def __init__(self, dropout:float):
        super().__init__()
        self.dropout=nn.Dropout(dropout)
        self.norm=LayerNormalization()

    def forward(self, x,sublayer):
        return x+self.dropout(self.norm(sublayer(x))) # question? why dropout here?


class EncoderBlock(nn.Module):
    def __init__(self, self_attention_block:MultiHeadAttentionBlock, feed_forward_block:FeedForwardBlock, dropout:float):
        super().__init__()
        self.self_attention_block=self_attention_block
        self.feed_forward_block=feed_forward_block
        self.residual_connection=nn.ModuleList([ResidualConnection(dropout) for _ in range(2)])

    def forward(self,x,src_mask=None):
        # Why lambda is needed here:
        # - ResidualConnection.forward() calls sublayer(x) with a single argument
        # - self_attention_block.forward() requires (q, k, v, mask) - 3-4 arguments
        # - feed_forward_block.forward() takes only (x) - 1 argument, so it works directly
        # The lambda adapts the interface: converts single-arg call to multi-arg call
        # For self-attention, q=k=v=x (same input for query, key, and value)
        x=self.residual_connection[0](x, lambda x: self.self_attention_block(x,x,x,src_mask))
        x=self.residual_connection[1](x,self.feed_forward_block)
        return x

class Encoder(nn.Module):
    def __init__(self, layers:nn.ModuleList):
        super().__init__()
        self.layers=layers
        self.norm=LayerNormalization()

    def forward(self,x,mask=None):
        for layer in self.layers:
            x=layer(x,mask)
        # Final normalization after encoder stack:
        # - NOT in the original "Attention is All You Need" paper
        # - Original paper: normalization is only within each EncoderBlock (via ResidualConnection)
        # - Encoder output goes directly to decoder without final normalization in original design
        # - Some modern implementations add this for training stability, but it's an addition, not from the paper
        # - If following the original paper exactly, this should be removed: return x
        return self.norm(x)


class DecoderBlock(nn.Module):
    def __init__(self, self_attention_block:MultiHeadAttentionBlock,cross_attention_block:MultiHeadAttentionBlock, feed_forward_block:FeedForwardBlock,dropout:float):
        super().__init__()
        self.self_attention_block=self_attention_block
        self.cross_attention_block=cross_attention_block
        self.residual_connection=nn.ModuleList([ResidualConnection(dropout) for _ in range(3)])
        self.feed_forward_block=feed_forward_block

    def forward(self,x,encoder_output, src_mask=None, target_mask=None):
        x=self.residual_connection[0](x, lambda x:self.self_attention_block(x,x,x,target_mask))
        x=self.residual_connection[1](x, lambda x:self.cross_attention_block(x,encoder_output,encoder_output,src_mask))
        x=self.residual_connection[2](x,self.feed_forward_block)
        return x

class Decoder(nn.Module):
    def __init__(self, layers:nn.ModuleList):
        super().__init__()
        self.layers=layers
        self.norm=LayerNormalization()

    def forward(self, x, encoder_output, src_mask=None, target_mask=None ):
        for layer in self.layers:
            x=layer(x, encoder_output, src_mask, target_mask)
        return self.norm(x)

class ProjectionLayer(nn.Module):
    def __init__(self, d_model:int, vocab_size:int):
        super().__init__()
        self.proj=nn.Linear(d_model, vocab_size)
    def forward(self,x):
        # (batch_size, seq_len, d_model) -->(batch_size, seq_len, vocab_size)
        return torch.log_softmax(self.proj(x),dim=-1) 

class Transformer(nn.Module):
    def __init__(self, encoder:Encoder, decoder:Decoder, src_embed:InputEmbeddings, tgt_embed:InputEmbeddings, src_pos:PositionalEncoding, tgt_pos:PositionalEncoding, projection_layer:ProjectionLayer):
        super().__init__()
        self.encoder=encoder
        self.decoder=decoder
        self.src_embed=src_embed
        self.tgt_embed=tgt_embed
        self.src_pos=src_pos
        self.tgt_pos=tgt_pos
        self.projection_layer=projection_layer

    def encode(self, src,src_mask):
        src=self.src_embed(src)
        src=self.src_pos(src)
        src=self.encoder(src,src_mask)
        return src
    
    def decode(self,  encoder_output, src_mask,tgt, tgt_mask):
        tgt=self.tgt_embed(tgt)
        tgt=self.tgt_pos(tgt)
        tgt=self.decoder(tgt,encoder_output,src_mask,tgt_mask)
        return tgt

    def project(self, x):
        return self.projection_layer(x)

def build_transformer(src_vocab_size:int, tgt_vocab_size:int, src_seq_len:int, tgt_seq_len:int,d_model:int=512, N:int=6, num_heads:int=8, dropout:float=0.1, d_ff:int=2048):
    # embedding layers
    src_embed=InputEmbeddings(d_model, src_vocab_size)
    tgt_embed=InputEmbeddings(d_model, tgt_vocab_size)

    # positional encoding layers
    src_pos=PositionalEncoding(d_model, src_seq_len,dropout)
    tgt_pos=PositionalEncoding(d_model, tgt_seq_len,dropout) # we can use the same as src_pos

    # encoder blocks
    encoder_blocks=[]
    for _ in range(N):
        encoder_self_attention_block=MultiHeadAttentionBlock(d_model, num_heads, dropout)
        encoder_feed_forward_block=FeedForwardBlock(d_model,d_ff, dropout)
        encoder_blocks.append(EncoderBlock(encoder_self_attention_block, encoder_feed_forward_block, dropout))

    # decoder blocks
    decoder_blocks=[]
    for _ in range(N):
        decoder_self_attention_block=MultiHeadAttentionBlock(d_model,num_heads,dropout)
        decoder_cross_attention_block=MultiHeadAttentionBlock(d_model, num_heads,dropout)
        decoder_feed_forward_block=FeedForwardBlock(d_model,d_ff, dropout)
        decoder_blocks.append(DecoderBlock(decoder_self_attention_block, decoder_cross_attention_block, decoder_feed_forward_block, dropout))

    # create encoder and decoder
    # must be wrapped by ModuleList,otherwise torch can't recursivly set the deices for them
    # if we only add model.to(device) on the top level
    encoder=Encoder(nn.ModuleList(encoder_blocks))
    decoder=Decoder(nn.ModuleList(decoder_blocks))

    projection_layer=ProjectionLayer(d_model, tgt_vocab_size)
    
    # Create transformer
    transformer=Transformer(encoder, decoder,src_embed,tgt_embed,src_pos,tgt_pos,projection_layer)
    
    # Initialize parameters: transformer.parameters() recursively includes ALL nested module parameters
    for p in transformer.parameters():
        if p.dim()>1:
            nn.init.xavier_uniform_(p)
    
    return transformer

