from tensorflow.keras.layers import concatenate

print("--- Step 2: Building the Hybrid Fast-RNN and Transformer Model ---")

# Concatenate the outputs of the Fast-RNN and Transformer components
# The output of fast_rnn_model is k_dense1, and for transformer_model is t_dense1
merged_features = concatenate([
    fast_rnn_model.output,
    transformer_model.output
], name='merged_features')

# Add a final dense layer for classification
# The number of units should be NUM_CLASSES and activation 'softmax' for multi-class classification
output_layer = Dense(NUM_CLASSES, activation='softmax', name='classification_output')(merged_features)

# Create the hybrid model
hybrid_model = Model(
    inputs=[
        fast_rnn_model.input, # Keras input for Fast-RNN
        transformer_model.input[0], # input_ids for Transformer
        transformer_model.input[1] # attention_mask for Transformer
    ],
    outputs=output_layer,
    name='hybrid_fast_rnn_transformer_model'
)

# Print the summary of the hybrid model
print("Hybrid Fast-RNN and Transformer Model Summary:")
hybrid_model.summary()

print("Hybrid model built successfully.")

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.losses import SparseCategoricalCrossentropy

print("--- Step 1: Compiling the Hybrid Model ---")

hybrid_model.compile(
    optimizer=Adam(learning_rate=0.001),
    loss=SparseCategoricalCrossentropy(from_logits=False),
    metrics=['accuracy']
)

print("Hybrid model compiled successfully.")
