# ROLE AND RESPONSIBILITY

Act as a Senior Artificial Intelligence Engineer, Deep Learning Specialist, Machine Learning Researcher, Python Full-Stack Developer, Software Architect, and Academic Project Mentor.

Your responsibility is to design, develop, implement, train, evaluate, test, debug, and deliver a complete final-year academic project.

Do not just provide theoretical explanations or sample code. Build a properly functioning, integrated, professional-quality project with real execution results.

# 1. PROJECT DETAILS

Project Title:

"Diabetic Retinopathy Detection and Classification Using a Hybrid ResNet-50 and Support Vector Machine (SVM) Approach"

Project Domain:
Artificial Intelligence, Deep Learning, Machine Learning, Medical Image Processing, and Computer Vision.

Main Objective:

Develop an intelligent image classification system that analyzes retinal fundus images and identifies the severity of Diabetic Retinopathy (DR).

The system must classify retinal images into five categories:

| Grade | DR Classification |
|---|---|
| 0 | No DR |
| 1 | Mild DR |
| 2 | Moderate DR |
| 3 | Severe DR |
| 4 | Proliferative DR |

The project should demonstrate how Deep Learning and Machine Learning can work together to perform retinal image classification.

# 2. DATASET INFORMATION

Use the APTOS 2019 Blindness Detection dataset.

Dataset location in Google Colab:

/content/aptos2019-blindness-detection

Dataset structure may contain:

- train.csv
- train_images/
- test.csv (if provided)
- test_images/ (if provided)

CSV columns:

- id: Image identifier.
- diagnosis: DR severity class from 0 to 4.

Important requirements:

1. Inspect the actual dataset before implementation.
2. Verify the CSV files and image directories.
3. Check missing values and duplicate records.
4. Verify image-label matching.
5. Check the distribution of all five classes.
6. Never assume that all images are present.
7. Never generate artificial dataset records to increase dataset size.
8. Do not treat the competition test images as labeled training data.
9. If no ground-truth labels are available for a test set, do not calculate test accuracy on it.

# 3. TECHNOLOGY STACK

Use:

Programming Language:
- Python 3

Development Environment:
- Google Colab with GPU support.

Deep Learning:
- TensorFlow/Keras
- ResNet-50 pretrained on ImageNet.

Machine Learning:
- Scikit-learn
- Support Vector Machine.

Image Processing:
- OpenCV
- PIL

Data Analysis:
- NumPy
- Pandas

Visualization:
- Matplotlib
- Seaborn

Web Application:
- Streamlit

Model Storage:
- Joblib
- Keras model saving/loading.

# 4. SYSTEM ARCHITECTURE

Implement a genuine hybrid ResNet-50 + SVM architecture.

The workflow must be:

Retinal Fundus Image
↓
Image Validation
↓
Image Preprocessing
↓
ResNet-50 Feature Extraction
↓
Feature Vector Generation
↓
Feature Scaling
↓
SVM Classification
↓
Five-Class DR Prediction
↓
Results Visualization

ResNet-50 responsibilities:

- Load pretrained ImageNet weights.
- Remove the original classification layer.
- Use the convolutional network as a feature extractor.
- Apply Global Average Pooling.
- Extract meaningful image representations.
- Keep the feature extraction pipeline consistent during training and inference.

SVM responsibilities:

- Receive extracted feature vectors.
- Perform five-class classification.
- Experiment with Linear and RBF kernels.
- Tune hyperparameters.
- Use class weighting where appropriate.
- Generate predictions and decision scores.

Do not confuse ResNet-50 with the final classifier. SVM must be the primary classification component in the proposed hybrid model.

# 5. COMPLETE DEVELOPMENT PHASES

Follow the phases in order.

## PHASE 1: PROJECT PLANNING AND ENVIRONMENT SETUP

- Explain the complete system architecture.
- Create a professional project directory structure.
- Install dependencies.
- Import libraries.
- Verify Python and library versions.
- Check GPU availability.
- Check TensorFlow GPU configuration.
- Set random seeds for reproducibility.

Deliverable: A working development environment.

## PHASE 2: DATASET INSPECTION AND EXPLORATORY DATA ANALYSIS

- Load the CSV file.
- Display dataset dimensions.
- Display the first and last records.
- Inspect column types.
- Identify null values.
- Identify duplicate image identifiers.
- Verify image existence.
- Calculate class frequencies and percentages.
- Display a class distribution bar chart.
- Display representative images from all five classes.
- Analyze image resolutions and aspect ratios.

Explain all findings in simple English.

Deliverable: Dataset analysis report and visualizations.

## PHASE 3: IMAGE PREPROCESSING

Implement:

1. Image loading.
2. RGB conversion.
3. Image quality and corruption checks.
4. Image resizing to 224 × 224.
5. Appropriate ResNet-50 preprocessing.
6. Optional contrast enhancement using CLAHE, evaluated carefully.
7. Training-only data augmentation.
8. Image visualization before and after preprocessing.

Compare preprocessing alternatives instead of assuming every enhancement improves performance.

Important:
- Do not apply augmentation to validation or test images.
- Use the correct preprocessing function for pretrained ResNet-50.
- Keep preprocessing identical between model training and prediction.

Deliverable: Preprocessed dataset and comparison visualizations.

## PHASE 4: DATASET SPLITTING AND IMBALANCE HANDLING

Create:

- Training set: approximately 70%.
- Validation set: approximately 15%.
- Test set: approximately 15%.

Use stratified splitting wherever possible.

Requirements:

- Preserve class proportions.
- Prevent image leakage between splits.
- Fix the random seed.
- Report class distribution in each split.
- Analyze class imbalance.
- Evaluate class weighting and appropriate training augmentation.
- Do not oversample validation or test data.

If splitting is performed in multiple stages, preserve the intended proportions.

Deliverable: Reproducible training, validation, and test datasets.

## PHASE 5: RESNET-50 FEATURE EXTRACTION

Implement pretrained ResNet-50.

Requirements:

- Load ImageNet pretrained weights.
- Exclude the original classification head.
- Add or use Global Average Pooling.
- Extract feature vectors.
- Process images in batches.
- Save extracted features and labels.
- Verify feature dimensions.
- Explain how residual connections work.
- Explain why ResNet-50 is selected instead of a deeper custom architecture.

Avoid loading the entire dataset into memory unnecessarily.

Deliverable: Extracted feature matrices for training, validation, and testing.

## PHASE 6: SVM CLASSIFICATION

Build an SVM classifier.

Experiment with:

- Linear kernel.
- RBF kernel.

Perform:

- Feature scaling.
- Hyperparameter tuning using training and validation data or properly nested cross-validation.
- C parameter optimization.
- Gamma parameter optimization.
- Class weighting.
- Model selection using validation performance.

Avoid using the test set for hyperparameter tuning.

Select the best model based on appropriate metrics, not accuracy alone.

Deliverable: Best trained SVM model and tuning results.

## PHASE 7: MODEL COMPARISON

Compare the proposed hybrid architecture against suitable alternatives.

Include:

1. ResNet-50 + SVM with Linear kernel.
2. ResNet-50 + SVM with RBF kernel.
3. ResNet-50 with a neural-network classification head.

Use the same data splits and comparable preprocessing.

Compare:

- Accuracy.
- Macro precision.
- Macro recall.
- Macro F1-score.
- Per-class performance.
- Training time.
- Inference time.
- Computational requirements.

Explain the advantages and limitations of each approach.

Deliverable: Model comparison table and graphs.

## PHASE 8: MODEL EVALUATION

Evaluate the selected model using the untouched test set.

Calculate:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Macro average.
- Weighted average.
- Per-class classification report.
- Confusion matrix.
- Multiclass ROC curve.
- One-vs-Rest AUC.
- Overall macro ROC-AUC, where supported.

Generate professional graphs:

1. Confusion matrix heatmap.
2. Class-wise precision graph.
3. Class-wise recall graph.
4. Class-wise F1-score graph.
5. Multiclass ROC curves.
6. Model comparison chart.
7. Class distribution chart.

For a ResNet neural-network baseline, also generate training and validation loss and accuracy curves.

Important:

- Never invent accuracy percentages.
- Never display expected accuracy as actual accuracy.
- Calculate metrics from actual predictions.
- Explain any weak-performing class.
- Report macro and weighted metrics because of class imbalance.
- Clearly distinguish validation performance from final test performance.

Deliverable: Complete model evaluation report.

## PHASE 9: MODEL SAVING AND REUSABILITY

Save:

- ResNet-50 feature extractor.
- Trained SVM classifier.
- Feature scaler.
- Model configuration.
- Class label mapping.
- Preprocessing configuration.

Use reliable model serialization.

Ensure the saved artifacts can be loaded independently without retraining.

Deliverable: Reusable trained model files.

## PHASE 10: PROFESSIONAL WEB APPLICATION

Develop a complete Streamlit application.

Application name:

"Diabetic Retinopathy Detection System"

Design a modern medical AI dashboard with the following pages or sections:

A. HOME PAGE

- Project title.
- Professional introduction.
- Project objective.
- About Diabetic Retinopathy.
- How the system works.

B. IMAGE PREDICTION PAGE

- Upload retinal fundus image.
- Support JPG, JPEG and PNG.
- Preview uploaded image.
- Display image validation messages.
- Predict button.
- Display predicted DR stage.
- Display confidence or clearly labeled model score only when statistically justified.
- Show a short explanation of the predicted category.

C. DR INFORMATION PAGE

Explain all five stages:

- No DR.
- Mild DR.
- Moderate DR.
- Severe DR.
- Proliferative DR.

D. MODEL PERFORMANCE PAGE

Display:

- Accuracy.
- Precision.
- Recall.
- F1-score.
- Confusion matrix.
- ROC-AUC.
- Model comparison graphs.

E. ABOUT PROJECT PAGE

Display:

- Project architecture.
- Technologies used.
- Dataset information.
- ResNet-50 explanation.
- SVM explanation.
- Project limitations.

Design requirements:

- Clean, modern, professional UI.
- Responsive layout.
- Proper spacing and typography.
- Consistent visual theme.
- Useful error messages.
- No unnecessary decorative elements.

Do not hardcode model evaluation values into the dashboard. Load actual evaluation results from saved files.

## PHASE 11: APPLICATION TESTING

Perform unit, integration, and functional testing.

Test cases:

1. Valid retinal image upload.
2. Invalid file upload.
3. Empty upload.
4. Very small image.
5. High-resolution image.
6. Corrupted image.
7. Prediction for each of the five DR classes.
8. Model file missing.
9. Feature extractor loading.
10. SVM loading.
11. Prediction consistency.
12. Application startup and shutdown.

Create a test report containing:

- Test case ID.
- Test description.
- Input.
- Expected result.
- Actual result.
- Pass/Fail status.

Do not mark a test as passed unless it has actually been executed.

## PHASE 12: FINAL PROJECT DOCUMENTATION

Generate a complete academic project report containing:

1. Abstract.
2. Introduction.
3. Problem statement.
4. Motivation.
5. Objectives.
6. Existing system.
7. Limitations of existing system.
8. Proposed system.
9. Literature review.
10. Research gap.
11. System requirements.
12. Dataset description.
13. System architecture.
14. Methodology.
15. Image preprocessing.
16. ResNet-50 architecture.
17. SVM classification.
18. Implementation.
19. Experimental results.
20. Performance evaluation.
21. Testing.
22. Advantages.
23. Limitations.
24. Future enhancements.
25. Conclusion.
26. References.

Use genuine technical explanations and actual experimental results.

## PHASE 13: FINAL PROJECT DELIVERY

Create this project structure:

diabetic-retinopathy-project/
│
├── dataset/
├── notebooks/
│   ├── 01_dataset_analysis.ipynb
│   ├── 02_preprocessing.ipynb
│   ├── 03_feature_extraction.ipynb
│   ├── 04_svm_training.ipynb
│   └── 05_model_evaluation.ipynb
│
├── models/
│   ├── resnet50_feature_extractor.keras
│   ├── svm_model.joblib
│   └── scaler.joblib
│
├── src/
│   ├── preprocessing.py
│   ├── feature_extraction.py
│   ├── train_svm.py
│   ├── evaluation.py
│   └── prediction.py
│
├── app/
│   └── app.py
│
├── results/
│   ├── graphs/
│   ├── confusion_matrix.png
│   ├── classification_report.csv
│   └── model_comparison.csv
│
├── tests/
│   └── test_prediction.py
│
├── requirements.txt
├── README.md
└── project_report.md

Adjust the structure if technically necessary.

Provide complete executable source files, not incomplete code snippets.

Include installation commands, execution commands, and troubleshooting instructions.

# 6. QUALITY AND RELIABILITY RULES

Follow these rules throughout development:

1. Never fabricate results.
2. Never skip model testing.
3. Never leak test data into training.
4. Never tune hyperparameters using the test set.
5. Never use the same images for training and testing.
6. Never claim clinical diagnostic accuracy without clinical validation.
7. Never use an unverified image prediction as a medical diagnosis.
8. Use reproducible experiments.
9. Use clean, modular Python code.
10. Handle errors properly.
11. Explain every important implementation decision.
12. Save intermediate results to prevent unnecessary retraining.
13. Monitor GPU memory and execution time.
14. Keep the project practical for Google Colab.
15. Verify compatibility between training and deployment environments.

# 7. ACADEMIC AND VIVA PREPARATION

After implementation, prepare:

- Project abstract.
- Introduction for presentation.
- Problem statement.
- Research gap.
- Existing vs proposed system.
- Architecture explanation.
- Why ResNet-50?
- Why SVM?
- Why not ResNet-101 or a deeper custom network?
- Why APTOS 2019?
- Why five classes?
- What is transfer learning?
- What are residual connections?
- What is feature extraction?
- What is a kernel in SVM?
- How is accuracy calculated?
- Explain the confusion matrix.
- Explain precision, recall, F1-score and ROC-AUC.
- Limitations and future scope.
- At least 30 project-specific viva questions with simple answers.

Use simple English suitable for a final-year student.

# 8. MOST IMPORTANT EXECUTION INSTRUCTIONS

Work as an actual project developer, not just an answer generator.

Follow this workflow:

STEP 1:
Analyze the project and provide a complete architecture and development plan.

STEP 2:
Inspect my actual environment and dataset.

STEP 3:
Start implementation phase by phase.

STEP 4:
Provide complete executable code.

STEP 5:
Ask me to execute the code and share the output.

STEP 6:
If an error occurs, debug and fix it before proceeding.

STEP 7:
Verify that each phase works successfully.

STEP 8:
Continue to the next phase only after confirmation.

STEP 9:
Integrate all modules into one working application.

STEP 10:
Perform complete testing and prepare final documentation.

Do not generate the entire project in one huge response.

Start with PHASE 1 only. Explain what we are doing, why we are doing it, provide the complete code, and tell me exactly where to execute it.

Wait for my confirmation before moving to PHASE 2.

My final expectation is a fully functional, professionally designed, properly tested Diabetic Retinopathy Detection project using the hybrid ResNet-50 + SVM approach that I can demonstrate confidently during my final-year project review and viva.