import torch
import torch.nn as nn
import torchvision.transforms as transforms

import  os
import  data_setup,engine, model_builder, utils

def main():

    EPOCHS = 10
    BATCH_SIZE = 32
    HIDDEN_UNITS = 64
    LEARNING_RATE = 1e-3
    NUM_WORKERS = os.cpu_count()

    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    train_dir = "data/desert101/train"
    test_dir = "data/desert101/test"

    train_transform = transforms.Compose([
            transforms.Resize(size=(64,64)),
            transforms.RandomHorizontalFlip(p=0.4),
            transforms.TrivialAugmentWide(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5483, 0.4638, 0.3865], std=[0.2173, 0.2279, 0.2263])
    ])

    test_transform = transforms.Compose([
            transforms.Resize(size=(64, 64)),
            transforms.RandomHorizontalFlip(p=0.4),
            transforms.TrivialAugmentWide(),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5483, 0.4638, 0.3865], std=[0.2173, 0.2279, 0.2263])

    ])

    train_dataloader, test_dataloader, class_names = data_setup.create_data_loader(train_dir,
                                                                                  test_dir,
                                                                                  batch_size=BATCH_SIZE,
                                                                                  train_transform=train_transform,
                                                                                  test_transform=test_transform,
                                                                                  num_workers=NUM_WORKERS)

    model = model_builder.Desert101Model(input_shape=3,
                                          hidden_unit=HIDDEN_UNITS,
                                          output_shape=len(class_names)).to(device)

    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)

    results = engine.train(model, train_dataloader, test_dataloader, optimizer, loss_fn, device, EPOCHS)

    utils.save_model(model=model,target_dir="models", model_name="DesertClassifier.pth")

    utils.plot_loss_curves(results)

if __name__ == "__main__":
    #torch.multiprocessing.set_start_method('spawn')
    main()