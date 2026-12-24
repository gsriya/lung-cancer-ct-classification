clc; clear; close all;

%% 1) Load datastores (folder is "Data")
imdsTrain = imageDatastore(fullfile("Data","train"), ...
    IncludeSubfolders=true, LabelSource="foldernames");

imdsVal = imageDatastore(fullfile("Data","valid"), ...
    IncludeSubfolders=true, LabelSource="foldernames");

imdsTest = imageDatastore(fullfile("Data","test"), ...
    IncludeSubfolders=true, LabelSource="foldernames");

disp("Train counts:"); disp(countEachLabel(imdsTrain))
disp("Valid counts:"); disp(countEachLabel(imdsVal))
disp("Test counts:");  disp(countEachLabel(imdsTest))

classes = categories(imdsTrain.Labels);
numClasses = numel(classes);

%% 2) Compute class weights (robust)
tbl = countEachLabel(imdsTrain);
tbl.Label = categorical(tbl.Label, classes);
tbl = sortrows(tbl, "Label");

classCounts  = tbl.Count;
classWeights = sum(classCounts) ./ (numClasses * classCounts);
w = classWeights(:);

disp("Class weights (aligned with classes):")
disp(table(classes, w, 'VariableNames', {'Class','Weight'}))

%% 3) Load pretrained ResNet18
net = resnet18;
inputSize = net.Layers(1).InputSize(1:2);

%% 4) Augmentation + resize (IMPORTANT: gray2rgb)
augmenter = imageDataAugmenter( ...
    RandRotation=[-10 10], ...
    RandXReflection=true, ...
    RandXTranslation=[-10 10], ...
    RandYTranslation=[-10 10]);

augTrain = augmentedImageDatastore(inputSize, imdsTrain, ...
    DataAugmentation=augmenter, ...
    ColorPreprocessing="gray2rgb");

augVal = augmentedImageDatastore(inputSize, imdsVal, ...
    ColorPreprocessing="gray2rgb");

augTest = augmentedImageDatastore(inputSize, imdsTest, ...
    ColorPreprocessing="gray2rgb");

%% 5) Replace final layers
lgraph = layerGraph(net);

lgraph = replaceLayer(lgraph, "fc1000", ...
    fullyConnectedLayer(numClasses, Name="fcNew", ...
    WeightLearnRateFactor=10, BiasLearnRateFactor=10));

weightedClassLayer = classificationLayer(Name="classNew", ...
    Classes=classes, ClassWeights=w);

lgraph = replaceLayer(lgraph, "ClassificationLayer_predictions", weightedClassLayer);

%% 6) Training options (stable)
options = trainingOptions("adam", ...
    InitialLearnRate=1e-4, ...
    MaxEpochs=12, ...
    MiniBatchSize=16, ...          % 16 is safer than 32 on Mac
    Shuffle="every-epoch", ...
    ValidationData=augVal, ...
    ValidationFrequency=25, ...
    Verbose=true, ...
    Plots="training-progress");

%% 7) Train
trainedNet_ResNet18 = trainNetwork(augTrain, lgraph, options);

%% 8) Evaluate on test set
[YPred, scores] = classify(trainedNet_ResNet18, augTest);
YTrue = imdsTest.Labels;

testAcc = mean(YPred == YTrue);
fprintf("✅ ResNet18 Test Accuracy: %.2f%%\n", testAcc*100);

figure;
confusionchart(YTrue, YPred);
title("Confusion Matrix - ResNet18 (Weighted)");

%% 9) Per-class Precision / Recall / F1 + Macro F1
C = confusionmat(YTrue, YPred);

precision = diag(C) ./ max(sum(C,1)', 1);
recall    = diag(C) ./ max(sum(C,2), 1);
f1        = 2*(precision.*recall) ./ max(precision + recall, eps);

resultsTable = table(classes, precision, recall, f1, ...
    'VariableNames', {'Class','Precision','Recall','F1'});

disp("=== Per-class metrics (ResNet18) ===");
disp(resultsTable);

fprintf("Macro Precision: %.3f | Macro Recall: %.3f | Macro F1: %.3f\n", ...
    mean(precision,'omitnan'), mean(recall,'omitnan'), mean(f1,'omitnan'));
