import os
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

NUM_WORKERS = os.cpu_count()

def create_data_loader(train_dir:str,
                       test_dir:str,
                       batch_size:int,
                       train_transform:transforms.Compose,
                       test_transform:transforms.Compose,
                       num_workers:int = NUM_WORKERS,):
    """Creates training and testing DataLoaders.

        Takes in a training directory and testing directory path and turns them into
        PyTorch Datasets and then into PyTorch DataLoaders.

        Args:
          train_dir: Path to training directory.
          test_dir: Path to testing directory.
          train_transform: torchvision transforms to perform on training data.
          test_transform: torchvision transforms to perform on test data.
          batch_size: Number of samples per batch in each of the DataLoaders.
          num_workers: An integer for number of workers per DataLoader.

        Returns:
          A tuple of (train_dataloader, test_dataloader, class_names).
          Where class_names is a list of the target classes.
          Example usage:
            train_dataloader, test_dataloader, class_names = create_dataloaders(train_dir=path/to/train_dir,
                test_dir=path/to/test_dir,
                transform=some_transform,
                batch_size=32,
                num_workers=4)
    """
    train_data = datasets.ImageFolder(train_dir, transform=train_transform, target_transform=None)
    test_data = datasets.ImageFolder(test_dir, transform=test_transform, target_transform=None)

    train_dataloader = DataLoader(train_data, shuffle=True, batch_size=batch_size, num_workers=num_workers)
    test_dataloader = DataLoader(test_data, shuffle=False, batch_size=batch_size, num_workers=num_workers)

    class_names = train_data.classes
    return train_dataloader, test_dataloader, class_names