import tensorflow as tf
import os 

class Linear_QNET(tf.keras.Model):
    def __init__(self, input_size, hidden_size, output_size):
        super(Linear_QNET, self).__init__()
        self.dense1 = tf.keras.layers.Dense(hidden_size, activation='relu', input_shape=(input_size,))
        self.dense2 = tf.keras.layers.Dense(output_size)  # linear output (no activation)

    def call(self, x):
        x = self.dense1(x)
        x = self.dense2(x)
        return x

    def save(self, file_name="model"):
     super().save(f"{file_name}.h5")

        
class QTrainer:
    def __init__(self, model, lr, gamma):
        self.lr = lr
        self.gamma = gamma
        self.model = model
        self.model.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=lr))
        
    def train_step(self, state, action, reward, next_state, done):
    # Convert inputs to tensors
        state = tf.convert_to_tensor(state, dtype=tf.float32)
        next_state = tf.convert_to_tensor(next_state, dtype=tf.float32)
        reward = tf.convert_to_tensor(reward, dtype=tf.float32)
        action = tf.convert_to_tensor(action, dtype=tf.int64)
        done = tf.convert_to_tensor(done, dtype=tf.float32)
        
        # Ensure the inputs are batched
        if len(state.shape) == 1:
            state = tf.expand_dims(state, 0)
            next_state = tf.expand_dims(next_state, 0)
            reward = tf.expand_dims(reward, 0)
            action = tf.expand_dims(action, 0)
            done = tf.expand_dims(done, 0)
        
        # Use gradient tape to record operations
        with tf.GradientTape() as tape:
            # Get current Q-values for state inside the tape
            pred = self.model(state, training=True)  # shape: (batch, output_size)
            
            # Get Q-values for next_state (without gradient tracking)
            pred_next = self.model(next_state, training=False)
            
            # Create target Q-values as a copy of predictions (so we only update for the taken actions)
            target = pred.numpy().copy()  # Make a NumPy copy
            
            for idx in range(len(done)):
                Q_new = reward[idx]
                if not done[idx]:
                    Q_new = reward[idx] + self.gamma * tf.reduce_max(pred_next[idx])
                # Update target for the action taken
                target[idx][tf.argmax(action[idx]).numpy()] = Q_new
            
            # Convert target back to tensor
            target = tf.convert_to_tensor(target, dtype=tf.float32)
            # Compute loss using a callable loss function
            loss_fn = tf.keras.losses.MeanSquaredError()
            loss = loss_fn(target, pred)
        
        # Compute gradients and apply them
        grads = tape.gradient(loss, self.model.trainable_variables)
        self.model.optimizer.apply_gradients(zip(grads, self.model.trainable_variables))
