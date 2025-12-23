from tokenizers import Tokenizer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from tokenizers import Encoding  # Import Encoding type for better IDE autocomplete

import torch
import torch.nn as nn
from torch.utils.data import Dataset

class BilingualDataset(Dataset):
    def __init__(self,ds, tokenizer_src:Tokenizer, tokenizer_tgt:Tokenizer, src_lang:str,tgt_lang:str,seq_len:int):
        super().__init__()
        self.ds=ds
        self.tokenizer_src=tokenizer_src
        self.tokenizer_tgt=tokenizer_tgt
        self.src_lang=src_lang
        self.tgt_lang=tgt_lang
        self.seq_len=seq_len

        # Verify special tokens have the same IDs in both tokenizers
        # This ensures SOS, EOS, PAD mean the same thing regardless of language
        special_tokens = ['[PAD]', '[SOS]', '[EOS]']
        for token in special_tokens:
            src_id = tokenizer_src.token_to_id(token)
            tgt_id = tokenizer_tgt.token_to_id(token)
            if src_id != tgt_id:
                raise ValueError(
                    f"Special token {token} has different IDs: "
                    f"src={src_id}, tgt={tgt_id}. "
                    f"Ensure tokenizers are trained with special tokens in the same order."
                )
        
        # Use consistent special token IDs (same for both tokenizers)
        # Since they're verified to be the same, we can use either tokenizer
        self.sos_token=torch.tensor([tokenizer_src.token_to_id('[SOS]')],dtype=torch.int64)
        self.eos_token=torch.tensor([tokenizer_src.token_to_id('[EOS]')],dtype=torch.int64)
        self.pad_token=torch.tensor([tokenizer_src.token_to_id('[PAD]')],dtype=torch.int64)

    def __len__(self):
        return len(self.ds)

    def __getitem__(self,idx):
        src_target_pair=self.ds[idx]
        src_text=src_target_pair['translation'][self.src_lang]
        tgt_text=src_target_pair['translation'][self.tgt_lang]

        # Store encoding result in typed variable to help IDE autocomplete
        enc_input: Encoding = self.tokenizer_src.encode(src_text)
        enc_input_tokens = enc_input.ids
        
        dec_target: Encoding = self.tokenizer_tgt.encode(tgt_text)
        dec_target_tokens = dec_target.ids
 
        enc_num_padding_tokens=self.seq_len-len(enc_input_tokens)-2 # -2 for [SOS] and [EOS]
        dec_num_padding_token=self.seq_len-len(dec_target_tokens)-1 # -1 for [EOS]

        if enc_num_padding_tokens<0 or dec_num_padding_token<0:
            raise ValueError("Sentence is too long")
        
        # Encoder input uses special tokens (same IDs for both tokenizers)
        encoder_input=torch.cat([
            self.sos_token,
            torch.tensor(enc_input_tokens),
            self.eos_token,
            torch.tensor([self.pad_token]*enc_num_padding_tokens,dtype=torch.int64)
        ],dim=0)
        
        # Decoder input uses special tokens (same IDs for both tokenizers)
        decoder_input=torch.cat([
            self.sos_token,
            torch.tensor(dec_target_tokens),
            torch.tensor([self.pad_token]*dec_num_padding_token,dtype=torch.int64)],dim=0)
        
        # Label uses special tokens (same IDs for both tokenizers)
        label=torch.cat([
            torch.tensor(dec_target_tokens),
            self.eos_token,
            torch.tensor([self.pad_token]*dec_num_padding_token,dtype=torch.int64)
        ],dim=0)

        assert encoder_input.shape[0]==self.seq_len
        assert decoder_input.shape[0]==self.seq_len
        assert label.shape[0]==self.seq_len
        return {
            "encoder_input":encoder_input,
            "decoder_input":decoder_input,
            "encoder_mask":(encoder_input!=self.pad_token).unsqueeze(0).unsqueeze(0).int(),
            # Decoder mask: (1, seq_len) broadcasts to (1, seq_len, seq_len) when & with causal_mask
            # Both (1, seq_len) and (1, 1, seq_len) work due to broadcasting, but (1, seq_len) is more concise
            "decoder_mask":(decoder_input!=self.pad_token).unsqueeze(0).int()&casual_mask(decoder_input.shape[0]),
            "label":label,
            "src_text":src_text,
            "tgt_text":tgt_text,
        }
        
def casual_mask(size):
    mask=torch.triu(torch.ones(1,size,size),diagonal=1).type(torch.int64)
    return mask==0