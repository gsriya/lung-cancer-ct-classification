clc; clear; close all;

%% Load data
imdsTrain = imageDatastore(fullfile("Data","train"), IncludeSubfolders=true, LabelSource="foldernames");
imdsVal   = imageDatastore(fullfile("Data","valid"), IncludeSubfolders=true, LabelSource="foldernames");
imdsTest  = imageDatastore(fullfile("Data","test"),  IncludeSubfolders=true, LabelSource="foldernames");

classes = categories(imdsTrain.Labels);
numClasses = numel(classes);

%% Class weights
tbl = countEachLabel(imdsTrain);
tbl.Label = categorical(tbl.Label, classes);
tbl = sortrows(tbl, "Label");
classCounts  = tbl.Count;
classWeights = sum(classCounts) ./ (numClasses * classCounts);
w = classWeights(:);

%% Network: ResNet50 (stronger than ResNet18)
net = resnet50;
inputSize = net.Layers(1).InputSize(1:2);

%% Augmentation (moderate)
augmenter = imageDataAugmenter( ...
    RandRotation=[-10 10], ...
    RandXReflection=true, ...
    RandXTranslation=[-10 10], ...
    RandYTranslation=[-10 10]);

augTrain = augmentedImageDatastore(inputSize, imdsTrain, DataAugmentation=augmenter, ColorPreprocessing="gray2rgb");
augVal   = augmentedImageDatastore(inputSize, imdsVal,   ColorPreprocessing="gray2rgb");
augTest  = augmentedImageDatastore(inputSize, imdsTest,  ColorPreprocessing="gray2rgb");

%% Replace final layers (ResNet50 uses different layer names)
lgraph = layerGraph(net);

lgraph = replaceLayer(lgraph, "fc1000", ...
    fullyConnectedLayer(numClasses, Name="fcNew", WeightLearnRateFactor=10, BiasLearnRateFactor=10));

lgraph = replaceLayer(lgraph, "ClassificationLayer_fc1000", ...
    classificationLayer(Name="classNew", Classes=classes, ClassWeights=w));

%% Training options (smaller LR, a bit more epochs)
options = trainingOptions("adam", ...
    InitialLearnRate=5e-5, ...
    MaxEpochs=15, ...
    MiniBatchSize=8, ...
    Shuffle="every-epoch", ...
    ValidationData=augVal, ...
    ValidationFrequency=25, ...
    Verbose=true, ...
    Plots="training-progress");

%% Train
trainedNet_ResNet50 = trainNetwork(augTrain, lgraph, options);

%% Test
[YPred, ~] = classify(trainedNet_ResNet50, augTest);
YTrue = imdsTest.Labels;

testAcc = mean(YPred == YTrue);
fprintf("✅ ResNet50 Test Accuracy: %.2f%%\n", testAcc*100);

figure; confusionchart(YTrue, YPred);
title("Confusion Matrix - ResNet50 (Weighted)");
