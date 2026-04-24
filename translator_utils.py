import os
import re
import pickle
import numpy as np
import tensorflow as tf
from string import digits

# Global variables to store the loaded models and tokenizers
_model = None
_encoder_model = None
_decoder_model = None
_eng_tokenizer = None
_hin_tokenizer = None
_max_encoder_seq_length = 100
_max_decoder_seq_length = 101

# Punctuation set from the notebook
_punctuation_set = {
    '!', '"', '#', '$', '%', '&', "'", '(', ')', '*', '+', ',', '-', '.', '/', 
    ':', ';', '<', '=', '>', '?', '@', '[', '\\', ']', '^', '_', '`', '{', '|', '}', '~',
    '।', '“', '”', '‘', '’', '॥', '…', '॰'
}
_remove_digits = str.maketrans('', '', digits)


def preprocess_english(text):
    """Preprocesses the input English text based on notebook logic."""
    text = text.lower()
    text = ''.join(ch for ch in text if ch not in _punctuation_set)
    text = text.translate(_remove_digits)
    text = text.strip()
    text = re.sub(r'\s+', ' ', text)
    # The notebook appended ' END' to training sentences, but for inference, we don't append it to the source.
    return text


def load_assets(model_path='s2s_model.keras', eng_tok_path='eng_tokenizer.pkl', hin_tok_path='hin_tokenizer.pkl'):
    """Loads the main model, tokenizers, and sets up inference models."""
    global _model, _encoder_model, _decoder_model, _eng_tokenizer, _hin_tokenizer
    
    # Avoid re-loading if already loaded
    if _model is not None:
        return

    # Load tokenizers
    with open(eng_tok_path, 'rb') as f:
        _eng_tokenizer = pickle.load(f)
    print("English tokenizer loaded successfully.")
        
    with open(hin_tok_path, 'rb') as f:
        _hin_tokenizer = pickle.load(f)
    print("Hindi tokenizer loaded successfully.")

    # Load main model
    print("Loading model. This may take a minute...")
    _model = tf.keras.models.load_model(model_path)
    print("Model loaded successfully.")

    # Derive encoder model
    encoder_inputs = _model.input[0]  # First input layer
    encoder_embedding = _model.get_layer('embedding')
    encoder_lstm = _model.get_layer('encoder_lstm')
    
    enc_emb = encoder_embedding(encoder_inputs)
    encoder_outputs, state_h_enc, state_c_enc = encoder_lstm(enc_emb)
    encoder_states = [state_h_enc, state_c_enc]
    
    _encoder_model = tf.keras.Model(encoder_inputs, encoder_states)
    
    # Derive decoder model
    decoder_inputs = _model.input[1]  # Second input layer
    decoder_embedding_layer = _model.get_layer('embedding_1')
    decoder_lstm = _model.get_layer('decoder_lstm')
    decoder_dense = _model.get_layer('decoder_dense')
    
    lstm_units = decoder_lstm.units
    decoder_state_input_h = tf.keras.Input(shape=(lstm_units,), name='input_h')
    decoder_state_input_c = tf.keras.Input(shape=(lstm_units,), name='input_c')
    decoder_states_inputs = [decoder_state_input_h, decoder_state_input_c]
    
    dec_emb_inf = decoder_embedding_layer(decoder_inputs)
    decoder_outputs_inf, state_h_dec, state_c_dec = decoder_lstm(
        dec_emb_inf, initial_state=decoder_states_inputs
    )
    decoder_states_inf = [state_h_dec, state_c_dec]
    decoder_outputs_inf = decoder_dense(decoder_outputs_inf)
    
    _decoder_model = tf.keras.Model(
        [decoder_inputs] + decoder_states_inputs, [decoder_outputs_inf] + decoder_states_inf
    )
    print("Inference models created successfully.")


def translate_sentence(input_sentence):
    """
    Translates an English sentence to Hindi using the sequence-to-sequence model.
    """
    if _model is None:
        raise ValueError("Model not loaded. Call load_assets() first.")
        
    # Preprocess text
    preproc_sentence = preprocess_english(input_sentence)
    
    # Tokenize and pad
    seq = _eng_tokenizer.texts_to_sequences([preproc_sentence])
    padded_seq = tf.keras.preprocessing.sequence.pad_sequences(seq, maxlen=_max_encoder_seq_length, padding='post')
    
    # Encode input to get state vectors
    states_value = _encoder_model.predict(padded_seq, verbose=0)
    
    # Generate empty target sequence of length 1
    # Populate the first token of target sequence with the start token 'start'
    target_seq = np.zeros((1, 1))
    
    # In the notebook, target sequences were mapped using START and END
    # Let's get the index for 'start'
    start_index = _hin_tokenizer.word_index.get('start')
    if start_index is None:
        start_index = _hin_tokenizer.word_index.get('START')
    if start_index is None:
        # Fallback to whatever word is start
        start_index = 1 
        
    target_seq[0, 0] = start_index
    
    stop_condition = False
    decoded_sentence = ""
    
    while not stop_condition:
        output_tokens, h, c = _decoder_model.predict([target_seq] + states_value, verbose=0)
        
        # Sample a token
        sampled_token_index = np.argmax(output_tokens[0, -1, :])
        sampled_word = None
        
        for word, index in _hin_tokenizer.word_index.items():
            if sampled_token_index == index:
                sampled_word = word
                break
                
        # Exit condition: hit max length or find 'end' token
        if sampled_word == 'end' or len(decoded_sentence.split()) >= _max_decoder_seq_length:
            stop_condition = True
        else:
            if sampled_word is not None:
                decoded_sentence += " " + sampled_word
                
        # Update target sequence
        target_seq = np.zeros((1, 1))
        target_seq[0, 0] = sampled_token_index
        
        # Update states
        states_value = [h, c]
        
    return decoded_sentence.strip()


if __name__ == "__main__":
    # Test script functionality
    load_assets()
    
    test_sentences = [
        "How are you?",
        "what is your name?",
        "I am fine.",
        "They've just won four government contracts to build off their ambulances"
    ]
    
    for sent in test_sentences:
        hindi = translate_sentence(sent)
        print(f"EN: {sent} -> HI: {hindi}")
