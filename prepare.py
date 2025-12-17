import pandas as pd
from pathlib import Path

# Load the preprocessed data from CSV
modeloutput = Path(__file__).parent / 'modeloutput'
combined_df = pd.read_csv(modeloutput / 'preprocessed_tweets.csv')

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from transformers import AutoTokenizer
from tensorflow.keras.layers import Input, Embedding, GRU, Dense, GlobalAveragePooling1D
from tensorflow.keras.models import Model

# Separate features (text) and labels (political_stance)
X = combined_df['tweet_content']
y = combined_df['political_stance']

print("--- Step 1: Splitting the dataset ---")
# 1. Split the data into training, validation, and test sets
# First, split into training (80%) and temp (20% for validation + test)
X_train, X_temp, y_train, y_temp = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

# Then, split the temp set into validation (10%) and test (10%)
X_val, X_test, y_val, y_test = train_test_split(X_temp, y_temp, test_size=0.5, random_state=42, stratify=y_temp)

print(f"Training set size: {len(X_train)} samples")
print(f"Validation set size: {len(X_val)} samples")
print(f"Test set size: {len(X_test)} samples")

print("Distribution of political_stance in training set:")
print(y_train.value_counts(normalize=True))
print("\nDistribution of political_stance in validation set:")
print(y_val.value_counts(normalize=True))
print("\nDistribution of political_stance in test set:")
print(y_test.value_counts(normalize=True))


print("\n--- Step 2: Tokenizing and Encoding for Fast-RNN (Keras Tokenizer) ---")

# Set a maximum sequence length for padding. This is a common practice for RNNs.
# A value of 100-128 is often sufficient for tweets.
MAX_SEQUENCE_LENGTH = 100

# Initialize Keras Tokenizer
k_tokenizer = Tokenizer(num_words=None, oov_token="<unk>") # num_words=None means it will consider all words

# Fit tokenizer on training text data
k_tokenizer.fit_on_texts(X_train)

# Convert text to sequences
X_train_keras_seq = k_tokenizer.texts_to_sequences(X_train)
X_val_keras_seq = k_tokenizer.texts_to_sequences(X_val)
X_test_keras_seq = k_tokenizer.texts_to_sequences(X_test)

# Pad sequences to a uniform length
X_train_keras_padded = pad_sequences(X_train_keras_seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
X_val_keras_padded = pad_sequences(X_val_keras_seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')
X_test_keras_padded = pad_sequences(X_test_keras_seq, maxlen=MAX_SEQUENCE_LENGTH, padding='post', truncating='post')

print(f"Original training sequence example (first tweet): {X_train_keras_seq[0][:10]}...")
print(f"Padded training sequence example (first tweet, first 10 tokens): {X_train_keras_padded[0][:10]}...")
print(f"Shape of X_train_keras_padded: {X_train_keras_padded.shape}")
print(f"Shape of X_val_keras_padded: {X_val_keras_padded.shape}")
print(f"Shape of X_test_keras_padded: {X_test_keras_padded.shape}")
print(f"Vocabulary size (Keras Tokenizer): {len(k_tokenizer.word_index)}")

print(
    "\n--- Step 3: Tokenizing and Encoding for Transformer Models (Hugging Face AutoTokenizer) ---"
)

# Load a pre-trained Transformer tokenizer
transformer_tokenizer = AutoTokenizer.from_pretrained(
    "bert-base-uncased"
)

# Define the maximum sequence length for the Transformer model. BERT-base-uncased typically handles up to 512 tokens.
TRANSFORMER_MAX_SEQUENCE_LENGTH = 128 # Using a common length for tweets to avoid excessive padding and memory usage

# Function to encode text data for Transformer models
def encode_texts(
    tokenizer, texts, max_length
):
    encoded_data = tokenizer.batch_encode_plus(
        texts.tolist(),
        add_special_tokens=True,
        max_length=max_length,
        padding="max_length",
        truncation=True,
        return_attention_mask=True,
        return_tensors="tf",  # Return TensorFlow tensors
    )
    return encoded_data["input_ids"], encoded_data["attention_mask"]


# Encode training, validation, and test text data
X_train_transformer_input_ids, X_train_transformer_attention_mask = encode_texts(
    transformer_tokenizer, X_train, TRANSFORMER_MAX_SEQUENCE_LENGTH
)
X_val_transformer_input_ids, X_val_transformer_attention_mask = encode_texts(
    transformer_tokenizer, X_val, TRANSFORMER_MAX_SEQUENCE_LENGTH
)
X_test_transformer_input_ids, X_test_transformer_attention_mask = encode_texts(
    transformer_tokenizer, X_test, TRANSFORMER_MAX_SEQUENCE_LENGTH
)

print("Transformer tokenizer loaded and text encoded.")
print(
    f"Shape of X_train_transformer_input_ids: {X_train_transformer_input_ids.shape}"
)
print(
    f"Shape of X_train_transformer_attention_mask: {X_train_transformer_attention_mask.shape}"
)
print(
    f"Shape of X_val_transformer_input_ids: {X_val_transformer_input_ids.shape}"
)
print(
    f"Shape of X_test_transformer_input_ids: {X_test_transformer_input_ids.shape}"
)

print("\n--- Step 4: Encoding Political Stance Labels (LabelEncoder) ---")

# Initialize LabelEncoder
label_encoder = LabelEncoder()

# Fit and transform the 'political_stance' column for training, validation, and test sets
y_train_encoded = label_encoder.fit_transform(y_train)
y_val_encoded = label_encoder.transform(y_val)
y_test_encoded = label_encoder.transform(y_test)

print(f"Original training labels (first 5): {y_train.head().tolist()}")
print(f"Encoded training labels (first 5): {y_train_encoded[:5].tolist()}")
print(f"Classes mapped by LabelEncoder: {label_encoder.classes_.tolist()}")
print(f"Shape of y_train_encoded: {y_train_encoded.shape}")
print(f"Shape of y_val_encoded: {y_val_encoded.shape}")
print(f"Shape of y_test_encoded: {y_test_encoded.shape}")


print("--- Step 1: Defining the Fast-RNN Model Component ---")

# 2. Define the vocabulary size for the Embedding layer
VOCAB_SIZE_KERAS = len(k_tokenizer.word_index) + 1

# 3. Define the embedding dimension
EMBEDDING_DIM = 128

# 4. Create an Input layer for the Keras padded sequences
k_input = Input(shape=(MAX_SEQUENCE_LENGTH,), name='keras_input')

# 5. Add an Embedding layer to convert token IDs to dense vectors
k_embedding = Embedding(input_dim=VOCAB_SIZE_KERAS,
                        output_dim=EMBEDDING_DIM,
                        input_length=MAX_SEQUENCE_LENGTH,
                        name='keras_embedding')(k_input)

# 6. Add a GRU layer
k_gru = GRU(128, return_sequences=False, name='keras_gru')(k_embedding)

# 7. Add a GlobalAveragePooling1D layer to reduce the sequence output to a fixed-size vector
# k_pooling = GlobalAveragePooling1D(name='keras_global_average_pooling')(k_embedding) # Alternative if GRU is return_sequences=True or if using no recurrent layer after embedding

# 8. Add one or more Dense layers for feature extraction
k_dense1 = Dense(64, activation='relu', name='keras_dense_1')(k_gru)

# 9. Create a Model instance for the Fast-RNN component
fast_rnn_model = Model(inputs=k_input, outputs=k_dense1, name='fast_rnn_component')

# 10. Print the summary of the Fast-RNN model component
print("Fast-RNN Model Component Summary:")
fast_rnn_model.summary()

print("Fast-RNN model component defined and summary printed.")

from tensorflow.keras.layers import Input, Embedding, GRU, Dense, GlobalAveragePooling1D
from tensorflow.keras.models import Model

print("--- Step 1: Defining the Fast-RNN Model Component ---")

# 2. Define the vocabulary size for the Embedding layer
VOCAB_SIZE_KERAS = len(k_tokenizer.word_index) + 1

# 3. Define the embedding dimension
EMBEDDING_DIM = 128

# 4. Create an Input layer for the Keras padded sequences
k_input = Input(shape=(MAX_SEQUENCE_LENGTH,), name='keras_input')

# 5. Add an Embedding layer to convert token IDs to dense vectors
k_embedding = Embedding(input_dim=VOCAB_SIZE_KERAS,
                        output_dim=EMBEDDING_DIM,
                        name='keras_embedding')(k_input)

# 6. Add a GRU layer
k_gru = GRU(128, return_sequences=False, name='keras_gru')(k_embedding)

# 7. Add a GlobalAveragePooling1D layer to reduce the sequence output to a fixed-size vector
# k_pooling = GlobalAveragePooling1D(name='keras_global_average_pooling')(k_embedding) # Alternative if GRU is return_sequences=True or if using no recurrent layer after embedding

# 8. Add one or more Dense layers for feature extraction
k_dense1 = Dense(64, activation='relu', name='keras_dense_1')(k_gru)

# 9. Create a Model instance for the Fast-RNN component
fast_rnn_model = Model(inputs=k_input, outputs=k_dense1, name='fast_rnn_component')

# 10. Print the summary of the Fast-RNN model component
print("Fast-RNN Model Component Summary:")
fast_rnn_model.summary()

print("Fast-RNN model component defined and summary printed.")

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy

print("--- Step 2: Compiling the Fast-RNN Model Component ---")

# Get the number of classes from the label encoder
NUM_CLASSES = len(label_encoder.classes_)

# Compile the Fast-RNN model component
fast_rnn_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss=SparseCategoricalCrossentropy(from_logits=False), # Assuming the Dense layer in the hybrid model will have activation 'softmax' or 'sigmoid'
    metrics=['accuracy']
)

print("Fast-RNN model component compiled successfully.")

from tensorflow.keras.layers import Input, Dense, Lambda
from transformers import TFBertModel
from tensorflow.keras.models import Model
import tensorflow as tf # Make sure tf is imported for dtypes

print("--- Step 1: Defining the Transformer Model Component ---")

# 1. Define the input layers for the Transformer model
t_input_ids = Input(shape=(TRANSFORMER_MAX_SEQUENCE_LENGTH,), dtype=tf.int32, name='input_ids')
t_attention_mask = Input(shape=(TRANSFORMER_MAX_SEQUENCE_LENGTH,), dtype=tf.int32, name='attention_mask')

# 2. Load a pre-trained TFBertModel (e.g., 'bert-base-uncased')
transformer_model_base = TFBertModel.from_pretrained(
    'bert-base-uncased',
    output_hidden_states=False, # We only need the pooled output for classification
    from_pt=True # Keep this as it fixed a previous TypeError
)

# Define a Lambda layer to wrap the TFBertModel call
def call_bert_model(inputs):
    input_ids, attention_mask = inputs
    # Pass inputs as positional arguments, and other arguments as keyword arguments
    # Ensure return_dict=False to match the tuple output expectation
    outputs = transformer_model_base(input_ids, attention_mask, return_dict=False, training=False)
    # Extract the pooled output (index 1 for pooler_output when return_dict=False)
    return outputs[1]

# Get the hidden size of the BERT model for the output_shape
BERT_HIDDEN_SIZE = transformer_model_base.config.hidden_size

# Apply the Lambda layer to encapsulate the TFBertModel call
pooled_output = Lambda(call_bert_model, output_shape=(BERT_HIDDEN_SIZE,), name='bert_wrapper')([t_input_ids, t_attention_mask])

# 5. Add one or more Dense layers on top of the pooled output for feature extraction
t_dense1 = Dense(128, activation='relu', name='transformer_dense_1')(pooled_output)

# 6. Create a Keras Model instance for the Transformer component
transformer_model = Model(
    inputs=[t_input_ids, t_attention_mask],
    outputs=t_dense1,
    name='transformer_component'
)

# 7. Print the summary of the Transformer model component
print("Transformer Model Component Summary:")
transformer_model.summary()

print("Transformer model component defined and summary printed.")


