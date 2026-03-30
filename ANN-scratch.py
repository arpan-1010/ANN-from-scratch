import pandas as pd
from sklearn.model_selection import train_test_split
import torch
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt

#set random seed for reproducibility
torch.manual_seed(42)

#check for GPU
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device : {device}")

df = pd.read_csv('fashion-mnist_train.csv')
df.head()

#create a 4x4 grid of images
fig, axes = plt.subplots(4, 4, figsize = (10, 10))
fig.suptitle("First 16 images", fontsize = 16)

#plot the first 16 images from the dataset
for i, ax in enumerate(axes.flat):
  img = df.iloc[i, 1:].values.reshape(28, 28)
  ax.imshow(img)
  ax.axis('off')
  ax.set_title(f"Label : {df.iloc[i, 0]}")

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.show()

X = df.iloc[:, 1:].values
y = df.iloc[:, 0].values
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

#scaling
X_train = X_train / 255.0
X_test = X_test / 255.0

#create custom dataset class
class CustomDataset(Dataset):

  def __init__(self, features, labels):
    self.features = torch.tensor(features, dtype=torch.float32)
    self.labels = torch.tensor(labels, dtype=torch.long)

  def __len__(self):
    return len(self.features)

  def __getitem__(self, index):
    return self.features[index], self.labels[index]

#create train_dataset obj
train_dataset = CustomDataset(X_train, y_train)

#create test_dataset obj
test_dataset = CustomDataset(X_test, y_test)#create train and test loader
train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True, pin_memory = True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False, pin_memory = True)

#define nn class
class NeuralNetwork(nn.Module):

  def __init__(self, num_features):
    super().__init__()

    self.model = nn.Sequential(
        nn.Linear(num_features, 128),
        nn.BatchNorm1d(128),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(128, 64),
        nn.BatchNorm1d(64),
        nn.ReLU(),
        nn.Dropout(p=0.3),
        nn.Linear(64, 10)
    )

  def forward(self, x):
    return self.model(x)

#set learning rate and epochs
epochs = 100
lr = 0.1

#instantiate the model
model = NeuralNetwork(X_train.shape[1])
model = model.to(device)

#loss function
criterion = nn.CrossEntropyLoss()

#optimizer
optimizer = optim.SGD(model.parameters(), lr = lr, weight_decay=1e-4)

#training loop
for epoch in range(epochs):

  total_epoch_loss = 0

  for batch_features, batch_labels in train_loader:

    #move data to gpu
    batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)

    #forward pass
    outputs = model(batch_features)

    #loss calculation
    loss = criterion(outputs, batch_labels)

    #back pass
    optimizer.zero_grad()
    loss.backward()

    #update grads
    optimizer.step()

    total_epoch_loss = total_epoch_loss + loss.item()

  avg_loss = total_epoch_loss / len(train_loader)
  print(f"Epoch : {epoch + 1}, Loss : {avg_loss}")

#set model to eval mode
model.eval()

#evaluation
total = 0
correct = 0

with torch.no_grad():

  for batch_features, batch_labels in test_loader:

    #move data to gpu
    batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)

    outputs = model(batch_features)

    _, predicted = torch.max(outputs, 1)

    total = total + batch_labels.shape[0]

    correct = correct + (predicted == batch_labels).sum().item()

print(f"Testing Accuracy : {correct / total * 100}%")

total = 0
correct = 0

with torch.no_grad():

  for batch_features, batch_labels in train_loader:

    #move data to gpu
    batch_features, batch_labels = batch_features.to(device), batch_labels.to(device)

    outputs = model(batch_features)

    _, predicted = torch.max(outputs, 1)

    total = total + batch_labels.shape[0]

    correct = correct + (predicted == batch_labels).sum().item()

print(f"Testing Accuracy : {correct / total * 100}%")