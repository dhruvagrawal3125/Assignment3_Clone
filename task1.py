import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, TensorDataset
import torchvision
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix, ConfusionMatrixDisplay, accuracy_score

class SimpleCNN(nn.Module):
    def __init__(self, num_classes=3):
        super(SimpleCNN, self).__init__()
        
        self.conv_layers = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2), 
            
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        
        self.fc_layers = nn.Linear(1568, num_classes) 

    def forward(self, x):
        x = self.conv_layers(x)
        x = x.view(x.size(0), -1) 
        x = self.fc_layers(x)
        return x

def filter_dataset(dataset, classes_to_keep):
    
    mask = np.isin(dataset.targets, classes_to_keep)
    
    data = dataset.data[mask]
    targets = dataset.targets[mask]
    
    data_tensor = torch.tensor(data, dtype=torch.float32).unsqueeze(1) / 255.0
    targets_tensor = torch.tensor(targets, dtype=torch.long)
    
    return TensorDataset(data_tensor, targets_tensor)


BATCH_SIZE = 64
EPOCHS = 10
LEARNING_RATE = 0.001
DATA_DIR = './data'

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print("Downloading and loading Fashion-MNIST dataset...")
train_dataset_full = torchvision.datasets.FashionMNIST(root=DATA_DIR, train=True, download=True)
test_dataset_full = torchvision.datasets.FashionMNIST(root=DATA_DIR, train=False, download=True)
print("Dataset download complete.")

CLASSES_TO_KEEP = [0, 1, 2]
TARGET_NAMES = ['T-shirt', 'Trouser', 'Pullover'] 

print(f"Filtering dataset to keep only: {TARGET_NAMES}...")
train_dataset = filter_dataset(train_dataset_full, CLASSES_TO_KEEP)
test_dataset = filter_dataset(test_dataset_full, CLASSES_TO_KEEP)
print("Filtering complete.")

train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)

model = SimpleCNN(num_classes=3).to(device)

print(f"\nModel initialized (Input: 1x28x28, Output: 3 classes)")

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)

train_loss_history = []
train_acc_history = []

print("\nStarting training...")
for epoch in range(EPOCHS):
    model.train() 
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
        
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = 100 * correct / total
    
    train_loss_history.append(epoch_loss)
    train_acc_history.append(epoch_acc)
    
    print(f"Epoch [{epoch+1}/{EPOCHS}], Loss: {epoch_loss:.4f}, Accuracy: {epoch_acc:.2f}%")

print("Finished Training.")

print("Plotting training log...")
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(train_loss_history, label='Training Loss')
plt.title('Training Loss')
plt.xlabel('Epoch')
plt.ylabel('Loss')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(train_acc_history, label='Training Accuracy')
plt.title('Training Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy (%)')
plt.legend()

plt.suptitle('Training Log')
plt.show()

print("Starting evaluation on test data...")
model.eval() 

all_labels = []
all_predictions = []

with torch.no_grad():
    for images, labels in test_loader:
        images, labels = images.to(device), labels.to(device)
        outputs = model(images)
        _, predicted = torch.max(outputs.data, 1)
        
        all_labels.extend(labels.cpu().numpy())
        all_predictions.extend(predicted.cpu().numpy())

if len(all_labels) > 0:
    print("\n--- Classification Report ---")
    report = classification_report(all_labels, all_predictions, target_names=TARGET_NAMES, zero_division=0)
    print(report)

    accuracy = accuracy_score(all_labels, all_predictions)
    print(f"--- Overall Test Accuracy ---")
    print(f"{accuracy * 100:.2f}%")

    print("\nPlotting confusion matrix...")
    cm = confusion_matrix(all_labels, all_predictions)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=TARGET_NAMES)

    disp.plot(cmap=plt.cm.Blues)
    plt.title('Confusion Matrix')
    plt.show()
else:
    print("\nSkipping test metrics because no test data was loaded.")

print("Task complete.")