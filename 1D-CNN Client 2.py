#!/usr/bin/env python
# coding: utf-8

# In[ ]:





# In[19]:


import socket
import pickle
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model

# Load local dataset
# Load the processed dataset
X_train = np.load("X_client2.npy")
y_train = np.load("y_client2.npy")

# Load local model
model = load_model("global_model.keras")

# Function to send data in chunks
def send_data(conn, data):
    serialized_data = pickle.dumps(data)
    data_size = len(serialized_data)
    conn.sendall(data_size.to_bytes(4, "big"))  # Send data size first
    conn.sendall(serialized_data)  # Send actual data

# Connect to the server
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect(("127.0.0.1", 8080))

for round_index in range(5):
    print(f"🚀 Training on Local Data (Round {round_index + 1})")
    
    model.fit(X_train, y_train, epochs=10, batch_size=16, verbose=1)

    # Get updated weights
    updated_weights = model.get_weights()
    data_size = X_train.shape[0]  # Number of training samples

    # Send weights to server
    send_data(client_socket, {"weights": updated_weights, "data_size": data_size})

    # Wait for server signal to continue
    signal = client_socket.recv(1024).decode()
    if signal == "NEXT_ROUND":
        print(f"✅ Server updated model. Proceeding to next round.")
    else:
        print("⚠️ Unexpected signal from server.")
        break

client_socket.close()


# In[ ]:


import socket
import pickle
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import load_model

# Load local dataset
# Load the processed dataset
X_train = np.load("X_client2.npy")
y_train = np.load("y_client2.npy")

# Load local model
model = load_model("global_model_lstm.keras")

# Function to send data in chunks
def send_data(conn, data):
    serialized_data = pickle.dumps(data)
    data_size = len(serialized_data)
    conn.sendall(data_size.to_bytes(4, "big"))  # Send data size first
    conn.sendall(serialized_data)  # Send actual data

# Connect to the server
client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
client_socket.connect(("127.0.0.1", 8080))

for round_index in range(5):
    print(f"🚀 Training on Local Data (Round {round_index + 1})")
    
    model.fit(X_train, y_train, epochs=10, batch_size=16, verbose=1)

    # Get updated weights
    updated_weights = model.get_weights()
    data_size = X_train.shape[0]  # Number of training samples

    # Send weights to server
    send_data(client_socket, {"weights": updated_weights, "data_size": data_size})

    # Wait for server signal to continue
    signal = client_socket.recv(1024).decode()
    if signal == "NEXT_ROUND":
        print(f"✅ Server updated model. Proceeding to next round.")
    else:
        print("⚠️ Unexpected signal from server.")
        break

client_socket.close()

