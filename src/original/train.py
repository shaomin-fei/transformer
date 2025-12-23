import os
# Fix OpenMP conflict on Windows - must be set before importing torch
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn

from datasets import load_dataset
from tokenizers import Tokenizer
from tokenizers.models import  WordLevel
from tokenizers.trainers import WordLevelTrainer
from tokenizers.pre_tokenizers import Whitespace

from pathlib import Path

from tqdm import tqdm

from torch.utils.data import DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter

from original.config import get_weights_file_path
from original.dataset import BilingualDataset, casual_mask
from original.model import build_transformer



# Standard special token IDs - these should be consistent across all tokenizers
# This ensures SOS, EOS, PAD mean the same thing regardless of language
SPECIAL_TOKEN_IDS = {
    '[PAD]': 0,
    '[SOS]': 1,
    '[EOS]': 2,
    '[UNK]': 3,
}

def greedy_decode(model, source, source_mask, tokenizer_src, tokenizer_tgt, max_len, device):
    sos_idx=tokenizer_tgt.token_to_id('[SOS]')
    eos_idx=tokenizer_tgt.token_to_id('[EOS]')

    encoder_output=model.encode(source,source_mask)

    decoder_input=torch.empty(1,1).fill_(sos_idx).type_as(source).to(device)
    while True:
        if decoder_input.size(1)==max_len:
            break
        decoder_mask=casual_mask(decoder_input.size(1)).type_as(source_mask).to(device)
        out=model.decode(encoder_output, source_mask, decoder_input, decoder_mask)

        prob=model.project(out[:,-1])
        #
        _,next_word=torch.max(prob,dim=1)
        decoder_input=torch.cat(
            [decoder_input,torch.empty(1,1).type_as(source).fill_(next_word.item()).to(device)],
            dim=1)
        if next_word.item()==eos_idx:
            break
    return decoder_input.squeeze(0)


def run_validation(model, validation_ds, tokenizer_src, tokenizer_tgt, max_len, device, print_msg, global_step,writer, num_examples=2):
    model.eval()
    count=0

    source_texts=[]
    expected=[]
    predicted=[]

    console_width=80

    with torch.no_grad():
        for batch in validation_ds:
            count+=1
            encoder_input=batch['encoder_input'].to(device)
            encoder_mask=batch['encoder_mask'].to(device)

            assert encoder_input.size(0)==1, "Batch size must be 1 for validation"
            model_out=greedy_decode(model, encoder_input,encoder_mask, tokenizer_src, tokenizer_tgt, max_len, device)
            source_text=batch['src_text'][0]
            target_text=batch['tgt_text'][0]
            model_out_text=tokenizer_tgt.decode(model_out.detach().cpu().numpy())
            source_texts.append(source_text)
            expected.append(target_text)
            predicted.append(model_out_text)

            print_msg('-'*console_width)
            print_msg(f"SOURCE: {source_text}")
            print_msg(f"TARGET: {target_text}")
            print_msg(f"PREDICTED: {model_out_text}")

            if count==num_examples:
                break
    if writer:
        # TorchMetrics CharErrorRate, BLEU, etc
        pass




def get_all_sentences(ds,lang):
    for item in ds:
        yield item['translation'][lang]

def get_or_build_tokenizer(config, ds, lang):
    tokenizer_path=Path(config['tokenizer_file'].format(lang))
    if not Path.exists(tokenizer_path):
        tokenizer=Tokenizer(WordLevel(unk_token='[UNK]'))
        tokenizer.pre_tokenizer=Whitespace()
        # Ensure special tokens are in consistent order: PAD, SOS, EOS, UNK
        # This helps ensure they get consistent IDs (though not guaranteed)
        trainer=WordLevelTrainer(special_tokens=['[PAD]','[SOS]','[EOS]','[UNK]'], min_frequency=2)
        tokenizer.train_from_iterator(get_all_sentences(ds,lang),trainer)
        tokenizer.save(str(tokenizer_path))
    else:
        tokenizer=Tokenizer.from_file(str(tokenizer_path))
    
    # Verify special tokens exist and optionally normalize IDs
    # Note: The tokenizers library assigns IDs during training, so we verify they exist
    # In practice, you might want to ensure consistent IDs by rebuilding tokenizers
    # or using a shared vocabulary approach
    for token in ['[PAD]', '[SOS]', '[EOS]', '[UNK]']:
        if tokenizer.token_to_id(token) is None:
            raise ValueError(f"Special token {token} not found in {lang} tokenizer")
    
    return tokenizer

def get_ds(config):
    ds_raw=load_dataset('opus_books', f'{config["lang_src"]}-{config["lang_tgt"]}',split='train')
    tokenizer_src=get_or_build_tokenizer(config, ds_raw, config['lang_src'])
    tokenizer_tgt=get_or_build_tokenizer(config, ds_raw, config['lang_tgt'])

    train_ds_size=int(0.9*len(ds_raw))
    val_ds_size=len(ds_raw)-train_ds_size

    train_ds_raw, val_ds_raw=random_split(ds_raw,[train_ds_size,val_ds_size])
    train_ds=BilingualDataset(train_ds_raw, tokenizer_src,tokenizer_tgt,config['lang_src'],config['lang_tgt'],config['seq_len'])
    val_ds=BilingualDataset(val_ds_raw, tokenizer_src,tokenizer_tgt,config['lang_src'],config['lang_tgt'],config['seq_len'])

    max_len_src=0
    max_len_tgt=0
    for item in ds_raw:
        src_ids=tokenizer_src.encode(item['translation'][config['lang_src']]).ids
        tgt_ids=tokenizer_tgt.encode(item['translation'][config['lang_tgt']]).ids
        max_len_src=max(max_len_src,len(src_ids))
        max_len_tgt=max(max_len_tgt,len(tgt_ids))
    print(f"Maximum length of source sentences: {max_len_src}")
    print (f"Maximum length of target sentences: {max_len_tgt}")

    train_dataloader=DataLoader(train_ds,batch_size=config['batch_size'],shuffle=True)
    val_dataloader=DataLoader(val_ds,batch_size=1,shuffle=True)
    return train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt

def get_model(config, vocab__src_len,vocab_tgt_len):
    model=build_transformer(vocab__src_len,vocab_tgt_len,config['seq_len'],config['seq_len'])
    return model

def train_model(config):
    device=torch.device('cuda' if torch.cuda.is_available() else 'mps' if torch.mps.is_available()  else  'cpu')
    print(f"Using device:{device}")

    Path(config['model_folder']).mkdir(parents=True,exist_ok=True)

    train_dataloader, val_dataloader, tokenizer_src, tokenizer_tgt=get_ds(config)
    model=get_model(config,tokenizer_src.get_vocab_size(),tokenizer_tgt.get_vocab_size())
    model.to(device)
    
    # tensorboard
    writer=SummaryWriter(config['experiment_name'])

    optimizer=torch.optim.Adam(model.parameters(),lr=config['lr'],eps=1e-9)


    initial_epoch=0
    global_step=0
    if config['preload']:
        model_filename=get_weights_file_path(config,config['preload'])
        print(f"Preloading model {model_filename}")
        state=torch.load(model_filename)
        initial_epoch=state['epoch']
        optimizer.load_state_dict(state['optimizer_state_dict'])
        global_step=state['global_step']
    # ignore_index: Since special tokens have consistent IDs across tokenizers,
    # we can use either tokenizer (they should have the same PAD token ID)
    loss_fn=nn.CrossEntropyLoss(ignore_index=tokenizer_tgt.token_to_id('[PAD]'),label_smoothing=0.1).to(device)

    for epoch in range(initial_epoch,config['num_epochs']):
        model.train()
        batch_iterator=tqdm(train_dataloader,desc=f"Processing epoch {epoch:02d}")
        for batch in batch_iterator:
            encoder_input=batch['encoder_input'].to(device) # (batch_size, seq_len)
            decoder_input=batch['decoder_input'].to(device) # (batch_size, seq_len)
            encoder_mask=batch['encoder_mask'].to(device) # (batch_size, 1, 1, seq_len)
            decoder_mask=batch['decoder_mask'].to(device) # (batch_size, 1, seq_len, seq_len)


            encoder_output=model.encode(encoder_input,encoder_mask) # (batch_size, seq_len, d_model)
            decoder_output=model.decode(encoder_output,encoder_mask,decoder_input,decoder_mask) # (batch_size, seq_len, d_model)

            proj_output=model.project(decoder_output) # (batch_size, seq_len, vocab_size)

            label=batch['label'].to(device) # (batch_size, seq_len)
             
            loss=loss_fn(proj_output.view(-1,tokenizer_tgt.get_vocab_size()),label.view(-1))
            batch_iterator.set_postfix({"loss":loss.item()})

            writer.add_scalar('train_loss',loss.item(),global_step)
            writer.flush()

            loss.backward()

            optimizer.step()
            optimizer.zero_grad()

            run_validation(model, val_dataloader, tokenizer_src, tokenizer_tgt, config['seq_len'], device, lambda msg:batch_iterator.write(msg), global_step, writer)
            
            global_step+=1

        model_filename=get_weights_file_path(config,f"{epoch:02d}.pt")
        torch.save({
            'epoch':epoch,
            'model_state_dict':model.state_dict(),
            'optimizer_state_dict':optimizer.state_dict(),
            'global_step':global_step,
            },model_filename)

# if __name__=='__main__':
#     warnings.filterwarnings("ignore")
#     config=get_config()
#     train_model(config)