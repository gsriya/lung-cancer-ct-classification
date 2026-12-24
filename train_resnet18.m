clc; clear; close all;

% Load training data
imdsTrain = imageDatastore(fullfile("Data","train"), ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames");

% Load validation data
imdsVal = imageDatastore(fullfile("Data","valid"), ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames");

% Load test data
imdsTest = imageDatastore(fullfile("Data","test"), ...
    IncludeSubfolders=true, ...
    LabelSource="foldernames");

disp("Classes detected:")
disp(categories(imdsTrain.Labels))

disp("Training counts:")
disp(countEachLabel(imdsTrain))

disp("Validation counts:")
disp(countEachLabel(imdsVal))

disp("Test counts:")
disp(countEachLabel(imdsTest))
