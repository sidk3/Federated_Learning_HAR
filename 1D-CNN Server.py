#!/usr/bin/env python
# coding: utf-8

# In[1]:


import os
os.rename("initial_har_cnn_model.keras", "global_model_cnn.keras")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:


import socket
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, save_model
import threading
from sklearn.metrics import confusion_matrix, classification_report

# Load the global model
global_model = load_model("global_model_cnn.keras")

# Function to receive data in chunks
def receive_data(conn):
    data_size_bytes = conn.recv(4)  # First 4 bytes for data size
    data_size = int.from_bytes(data_size_bytes, 'big')
    data = b''

    while len(data) < data_size:
        packet = conn.recv(4096)
        if not packet:
            break
        data += packet
    
    return pickle.loads(data)

# Function to send signal to clients
def send_signal(conn, signal):
    conn.sendall(signal.encode())

# Function to handle each client
import sys

def handle_client(conn, addr, client_id, client_weights, client_data_sizes):
    print(f"🔹 Connected to Client {client_id + 1}: {addr}")

    for round_index in range(5):  # 5 training rounds
        print(f"Receiving data from Client {client_id + 1} (Round {round_index + 1})")
        
        data = receive_data(conn)
        
        # Calculate the size of the received data (in bytes)
        data_size = sys.getsizeof(pickle.dumps(data))  # Serialize and measure size
        print(f"📦 Size of received data from Client {client_id + 1}: {data_size} bytes")
        
        client_weights[client_id].append(data["weights"])
        client_data_sizes[client_id].append(data_size)  # Store the data size
        
        print(f"✅ Weights received from Client {client_id + 1} (Round {round_index + 1})")
        client_ready_events[client_id].set()
        aggregation_event.wait()
        aggregation_event.clear()

        send_signal(conn, "NEXT_ROUND")  # Tell client to continue
    
    conn.close()

# **Federated Parameter Averaging (FedPA)**
def fedpa_aggregate(client_weights, client_data_sizes):
    total_samples = sum(sum(sizes) for sizes in client_data_sizes)
    aggregated_weights = []

    for weights_tuple in zip(*client_weights):
        aggregated_weight = sum(client_size * weights
                                for sizes, weights in zip(client_data_sizes, weights_tuple)
                                for client_size in sizes) / total_samples
        aggregated_weights.append(aggregated_weight)
    
    return aggregated_weights

# Set up server socket
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind(("127.0.0.1", 8080))
server_socket.listen(2)  # Expecting 2 clients

print("🌍 Server is waiting for client connections...")

clients = []
client_weights = {0: [], 1: []}
client_data_sizes = {0: [], 1: []}
threads = []
client_ready_events = [threading.Event(), threading.Event()]
aggregation_event = threading.Event()

# Accept connections from clients
for i in range(2):
    conn, addr = server_socket.accept()
    thread = threading.Thread(target=handle_client, args=(conn, addr, i, client_weights, client_data_sizes))
    thread.start()
    threads.append(thread)
    clients.append(conn)

# Start federated learning rounds
for round_index in range(5):
    print(f"🕒 Waiting for all clients to send weights (Round {round_index + 1})...")
    
    client_ready_events[0].wait()
    client_ready_events[1].wait()

    print(f"🔄 Aggregating weights (Round {round_index + 1})...")
    
    aggregated_weights = fedpa_aggregate(
        [client_weights[0][-1], client_weights[1][-1]],
        [client_data_sizes[0][-1:], client_data_sizes[1][-1:]]
    )

    global_model.set_weights(aggregated_weights)
    save_model(global_model, "final_har_cnn_model.keras")

    print(f"✅ Global Model Updated (Round {round_index + 1})")
    
    aggregation_event.set()
    
    client_ready_events[0].clear()
    client_ready_events[1].clear()

server_socket.close()
print("🔴 Federated Training Completed!")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[17]:


import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from tensorflow.keras.models import load_model

# Load the global model
global_model = load_model("final_har_cnn_model.keras")

# Load the test dataset
X_test = np.load("X_test_raw.npy")  # Replace with your test data
y_test = np.load("y_test_raw.npy")  # Replace with your test labels

# ✅ Ensure the test data has the correct shape (num_samples, 100, 54)
if X_test.shape[2] == 51:
    X_test = np.pad(X_test, ((0, 0), (0, 0), (0, 3)), mode='constant')  # Add 3 missing features
    print(f"✅ Test features padded to match model input. New shape: {X_test.shape}")

# Make predictions on the test dataset
y_pred = global_model.predict(X_test)
y_pred_classes = np.argmax(y_pred, axis=1)  # Convert probabilities to class labels
y_true_classes = np.argmax(y_test, axis=1)  # Convert one-hot encoded labels to class indices

# Compute accuracy
accuracy = accuracy_score(y_true_classes, y_pred_classes)
print(f"✅ Test Accuracy: {accuracy * 100:.2f}%")

# Compute confusion matrix
conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)
print("📊 Confusion Matrix:")
print(conf_matrix)

# Generate classification report
class_report = classification_report(y_true_classes, y_pred_classes)
print("📝 Classification Report:")
print(class_report)


# In[18]:


from sklearn.metrics import ConfusionMatrixDisplay
import matplotlib.pyplot as plt

# Use activity IDs as display labels
display_labels = [1, 2, 3, 4, 5, 6, 7, 12, 13, 16, 17, 24]

# Create ConfusionMatrixDisplay object
disp = ConfusionMatrixDisplay(confusion_matrix=conf_matrix, display_labels=display_labels)

# Plot the confusion matrix
plt.figure(figsize=(10, 8))
disp.plot(cmap=plt.cm.Reds, xticks_rotation='vertical')
plt.title("Confusion Matrix")
plt.show()


# In[ ]:





# In[ ]:





# In[6]:


import socket
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model, save_model
import threading
from sklearn.metrics import confusion_matrix, classification_report

# Load the global model
global_model = load_model("global_model_lstm.keras")

# Function to receive data in chunks
def receive_data(conn):
    data_size_bytes = conn.recv(4)  # First 4 bytes for data size
    data_size = int.from_bytes(data_size_bytes, 'big')
    data = b''

    while len(data) < data_size:
        packet = conn.recv(4096)
        if not packet:
            break
        data += packet
    
    return pickle.loads(data)

# Function to send signal to clients
def send_signal(conn, signal):
    conn.sendall(signal.encode())

# Function to handle each client
import sys

def handle_client(conn, addr, client_id, client_weights, client_data_sizes):
    print(f"🔹 Connected to Client {client_id + 1}: {addr}")

    for round_index in range(5):  # 5 training rounds
        print(f"Receiving data from Client {client_id + 1} (Round {round_index + 1})")
        
        data = receive_data(conn)
        
        # Calculate the size of the received data (in bytes)
        data_size = sys.getsizeof(pickle.dumps(data))  # Serialize and measure size
        print(f"📦 Size of received data from Client {client_id + 1}: {data_size} bytes")
        
        client_weights[client_id].append(data["weights"])
        client_data_sizes[client_id].append(data_size)  # Store the data size
        
        print(f"✅ Weights received from Client {client_id + 1} (Round {round_index + 1})")
        client_ready_events[client_id].set()
        aggregation_event.wait()
        aggregation_event.clear()

        send_signal(conn, "NEXT_ROUND")  # Tell client to continue
    
    conn.close()

# **Federated Parameter Averaging (FedPA)**
def fedpa_aggregate(client_weights, client_data_sizes):
    total_samples = sum(sum(sizes) for sizes in client_data_sizes)
    aggregated_weights = []

    for weights_tuple in zip(*client_weights):
        aggregated_weight = sum(client_size * weights
                                for sizes, weights in zip(client_data_sizes, weights_tuple)
                                for client_size in sizes) / total_samples
        aggregated_weights.append(aggregated_weight)
    
    return aggregated_weights

# Set up server socket
server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
server_socket.bind(("127.0.0.1", 8080))
server_socket.listen(2)  # Expecting 2 clients

print("🌍 Server is waiting for client connections...")

clients = []
client_weights = {0: [], 1: []}
client_data_sizes = {0: [], 1: []}
threads = []
client_ready_events = [threading.Event(), threading.Event()]
aggregation_event = threading.Event()

# Accept connections from clients
for i in range(2):
    conn, addr = server_socket.accept()
    thread = threading.Thread(target=handle_client, args=(conn, addr, i, client_weights, client_data_sizes))
    thread.start()
    threads.append(thread)
    clients.append(conn)

# Start federated learning rounds
for round_index in range(5):
    print(f"🕒 Waiting for all clients to send weights (Round {round_index + 1})...")
    
    client_ready_events[0].wait()
    client_ready_events[1].wait()

    print(f"🔄 Aggregating weights (Round {round_index + 1})...")
    
    aggregated_weights = fedpa_aggregate(
        [client_weights[0][-1], client_weights[1][-1]],
        [client_data_sizes[0][-1:], client_data_sizes[1][-1:]]
    )

    global_model.set_weights(aggregated_weights)
    save_model(global_model, "final_har_lstm_model.keras")

    print(f"✅ Global Model Updated (Round {round_index + 1})")
    
    aggregation_event.set()
    
    client_ready_events[0].clear()
    client_ready_events[1].clear()

server_socket.close()
print("🔴 Federated Training Completed!")


# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:





# In[ ]:




