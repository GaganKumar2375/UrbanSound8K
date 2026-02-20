# TEAM ROLES & RESPONSIBILITIES
## UrbanSound8K Violence Detection Project
## 4-Member Team Division

---

# 👥 **TEAM STRUCTURE**

## **Team Member 1: Data Engineer & Preprocessing Specialist**
## **Team Member 2: CNN Model Developer & Training Specialist**
## **Team Member 3: ResNet+Attention Model Developer & Optimization Specialist**
## **Team Member 4: Full-Stack Developer & Deployment Specialist**

---

# 🔵 **TEAM MEMBER 1: DATA ENGINEER & PREPROCESSING SPECIALIST**

## **Primary Responsibilities**

### **1. Dataset Management**
- ✅ Downloaded and organized UrbanSound8K dataset (8,732 audio samples)
- ✅ Understood dataset structure (10 folds, 10 classes)
- ✅ Analyzed class distribution and imbalance
- ✅ Created train/test split strategy (80/20 with stratification)

### **2. Audio Feature Extraction**
- ✅ Implemented mel spectrogram extraction using Librosa
- ✅ Configured parameters:
  - Sample rate: 22,050 Hz
  - Mel bands: 128
  - FFT window: 2048
  - Hop length: 512
- ✅ Converted audio to (16, 8, 1) input shape for models
- ✅ Created `extract_features.py` script

### **3. Data Augmentation**
- ✅ Implemented 4× data augmentation techniques:
  - **Noise Injection**: Add random Gaussian noise
  - **Time Stretching**: Speed up/slow down audio (±20%)
  - **Pitch Shifting**: Change pitch (±2 semitones)
- ✅ Expanded dataset from 8,732 → 34,928 samples
- ✅ Saved augmented features in `augmented_features.npz`

### **4. Data Preprocessing Pipeline**
- ✅ Normalized audio features (0-1 range)
- ✅ Handled missing/corrupted audio files
- ✅ Created consistent input format for models
- ✅ Documented preprocessing steps

### **5. Exploratory Data Analysis (EDA)**
- ✅ Analyzed audio duration distribution
- ✅ Visualized waveforms and spectrograms
- ✅ Identified class-specific audio patterns
- ✅ Created sample visualizations

---

## **Key Deliverables**
1. ✅ `extract_features.py` - Feature extraction script
2. ✅ `augmented_features.npz` - Processed dataset (34,928 samples)
3. ✅ Documentation of preprocessing pipeline
4. ✅ EDA visualizations and insights

## **Technologies Used**
- **Librosa** 0.11.0 - Audio processing
- **NumPy** 2.3.4 - Array operations
- **Pandas** - Data manipulation
- **Matplotlib/Seaborn** - Visualization
- **SciPy** 1.16.3 - Signal processing

## **Skills Demonstrated**
- Audio signal processing
- Feature engineering for deep learning
- Data augmentation techniques
- Python programming
- Data pipeline development

## **Interview Questions You Can Answer**
1. What audio features did you extract and why mel spectrograms?
2. How did you perform data augmentation?
3. Why augment the dataset 4x?
4. What is the input shape (16, 8, 1) and what does each dimension mean?
5. How did you handle class imbalance?
6. What preprocessing challenges did you face?
7. Explain the mel spectrogram extraction process.
8. What is the difference between MFCC and mel spectrogram?

---

# 🟢 **TEAM MEMBER 2: CNN MODEL DEVELOPER & TRAINING SPECIALIST**

## **Primary Responsibilities**

### **1. CNN Model Architecture Design**
- ✅ Designed 3-block Convolutional Neural Network
- ✅ Architecture:
  - Block 1: Conv2D(32) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
  - Block 2: Conv2D(64) → BatchNorm → ReLU → MaxPool → Dropout(0.25)
  - Block 3: Conv2D(128) → BatchNorm → ReLU → MaxPool → Dropout(0.4)
  - Dense: 256 → Dropout(0.5) → 10 (Softmax)
- ✅ Total parameters: 956,362
- ✅ Model size: 11.05 MB

### **2. Model Training**
- ✅ Configured training pipeline:
  - Optimizer: Adam (learning rate = 0.001)
  - Loss: Sparse Categorical Crossentropy
  - Batch size: 64
  - Epochs: 100
- ✅ Implemented callbacks:
  - EarlyStopping (patience=15)
  - ReduceLROnPlateau (patience=10, factor=0.5)
  - ModelCheckpoint (save best model)
- ✅ Trained on augmented dataset (27,942 training samples)

### **3. Overfitting Prevention**
- ✅ Implemented Dropout layers (0.25, 0.4, 0.5)
- ✅ Used Batch Normalization after each Conv layer
- ✅ Applied 20% validation split
- ✅ Used class weights to handle imbalance
- ✅ Monitored training vs validation metrics

### **4. Model Evaluation**
- ✅ Achieved **96.12% test accuracy**
- ✅ Critical metric: **97.0% Gun Shot detection**
- ✅ Test loss: 0.0414 (very low)
- ✅ Generated confusion matrix
- ✅ Calculated per-class accuracy for all 10 classes
- ✅ Created training history plots (accuracy & loss curves)

### **5. Model Optimization**
- ✅ Fine-tuned hyperparameters
- ✅ Analyzed learning curves
- ✅ Optimized for violence detection (Gun Shot class)
- ✅ Saved best model as `urban_sound_model_augmented.h5`

---

## **Key Deliverables**
1. ✅ `urban_sound_model_augmented.h5` - Trained CNN model (11 MB)
2. ✅ `CNN_Training_Plots.png` - Training visualization
3. ✅ `cnn_confusion_matrix.png` - Performance matrix
4. ✅ Training logs and metrics

## **Technologies Used**
- **TensorFlow** 2.20.0 - Deep learning framework
- **Keras** 3.12.0 - High-level neural networks API
- **NumPy** - Numerical computing
- **Matplotlib** - Visualization
- **Scikit-learn** - Evaluation metrics

## **Skills Demonstrated**
- Deep learning model architecture design
- Convolutional Neural Networks (CNNs)
- Regularization techniques (Dropout, BatchNorm)
- Hyperparameter tuning
- Model training and optimization
- Performance evaluation

## **Interview Questions You Can Answer**
1. Explain the CNN architecture you designed.
2. Why did you use 3 convolutional blocks?
3. What is the purpose of Dropout and BatchNormalization?
4. What optimizer and loss function did you use?
5. How did you prevent overfitting?
6. What is your model's accuracy on Gun Shot detection?
7. Why is CNN better than ResNet+Attention for this task?
8. Explain the training process step-by-step.
9. What callbacks did you use during training?
10. How many parameters does your CNN model have?

## **Achievements**
🏆 **Best performing model** (96.12% accuracy)  
🏆 **Best violence detection** (97.0% Gun Shot)  
🏆 **Most efficient** (4x fewer parameters than ResNet)  
🏆 **Production-ready model**  

---

# 🟡 **TEAM MEMBER 3: ResNet+ATTENTION MODEL DEVELOPER & OPTIMIZATION SPECIALIST**

## **Primary Responsibilities**

### **1. ResNet+Attention Architecture Design**
- ✅ Designed sophisticated Residual Network with Attention
- ✅ Architecture:
  - Initial Conv2D(64)
  - Stage 1: 2 Residual Blocks (64 filters) + Attention
  - Stage 2: 2 Residual Blocks (128 filters) + Attention
  - Stage 3: 2 Residual Blocks (256 filters) + Attention
  - Global Attention Pooling
  - Dense: 512 → 256 → 10 (Softmax)
- ✅ Total parameters: 3,778,735
- ✅ Model size: 36.04 MB

### **2. Advanced Techniques Implementation**
- ✅ **Residual Blocks**: Skip connections to enable deep learning
- ✅ **Channel Attention**: Focus on important frequency bands
- ✅ **Spatial Attention**: Focus on important time-frequency regions
- ✅ **Dropout**: 0.3, 0.4, 0.5 across stages
- ✅ **Batch Normalization**: After every convolution

### **3. Model Training & Optimization**
- ✅ Configured training:
  - Optimizer: Adam (learning rate = 0.0003, lower for stability)
  - Loss: Sparse Categorical Crossentropy
  - Batch size: 64
  - Epochs: 100
- ✅ Same callbacks as CNN (EarlyStopping, ReduceLR, Checkpoint)
- ✅ Created `Resnet+Attention.py` training script

### **4. Model Evaluation & Analysis**
- ✅ Achieved **94.01% test accuracy**
- ✅ Gun Shot detection: **96.66%**
- ✅ Best at Jackhammer: **97.9%**
- ✅ Test loss: 0.1145
- ✅ Generated confusion matrix
- ✅ Created training history plots

### **5. Comparative Analysis**
- ✅ Compared ResNet+Attention vs CNN performance
- ✅ Analyzed per-class accuracies
- ✅ Identified strengths: Complex pattern recognition
- ✅ Identified weaknesses: Overkill for small input size
- ✅ Created `Compare Resnet vs CNN code.py`
- ✅ Generated comparison report

### **6. Research & Documentation**
- ✅ Documented attention mechanism implementation
- ✅ Explained residual connections
- ✅ Created architecture diagrams
- ✅ Wrote technical justification for design choices

---

## **Key Deliverables**
1. ✅ `resnet_attention_model.h5` - Trained ResNet model (36 MB)
2. ✅ `Resnet+Attention.py` - Training script
3. ✅ `ResNet_Attention_Training_Plots.png` - Training visualization
4. ✅ `resnet_attention_confusion_matrix.png` - Performance matrix
5. ✅ `Compare Resnet vs CNN code.py` - Comparison script
6. ✅ `Compare Resnet vs CNN1.txt` - Comparison report

## **Technologies Used**
- **TensorFlow** 2.20.0 - Deep learning framework
- **Keras** 3.12.0 - Neural networks API
- **NumPy** - Numerical computing
- **Matplotlib/Seaborn** - Visualization
- **Scikit-learn** - Metrics

## **Skills Demonstrated**
- Advanced deep learning architectures
- Residual networks (ResNet)
- Attention mechanisms (CBAM)
- Model comparison and benchmarking
- Research-oriented development
- Technical documentation

## **Interview Questions You Can Answer**
1. What is ResNet and why use residual connections?
2. Explain the attention mechanism you implemented.
3. What is channel attention vs spatial attention?
4. Why did ResNet+Attention have lower accuracy than CNN?
5. What is the vanishing gradient problem and how do residuals solve it?
6. How many residual blocks did you use?
7. Why use lower learning rate (0.0003) for ResNet?
8. What are the advantages of your ResNet architecture?
9. In which class does ResNet outperform CNN?
10. How many parameters does ResNet have compared to CNN?

## **Achievements**
🏆 **Most sophisticated architecture**  
🏆 **Best Jackhammer detection** (97.9%)  
🏆 **Advanced attention mechanisms**  
🏆 **Comprehensive model comparison**  

---

# 🔴 **TEAM MEMBER 4: FULL-STACK DEVELOPER & DEPLOYMENT SPECIALIST**

## **Primary Responsibilities**

### **1. Web Application Development**
- ✅ Built Flask web application (`app.py`)
- ✅ Features:
  - Audio file upload interface
  - Real-time prediction display
  - Model selection (CNN, CNN Augmented, ResNet+Attention)
  - Results visualization (Violent, High Alert, Normal)
  - Top 3 predictions with confidence scores
- ✅ Created modern, responsive UI (`templates/index.html`)

### **2. Backend Development**
- ✅ Implemented prediction API endpoints:
  - `/` - Home page
  - `/predict` - Audio classification
  - `/history` - Detection history (optional)
  - `/statistics` - Analytics (optional)
- ✅ Integrated both models (CNN & ResNet)
- ✅ Audio file handling and validation
- ✅ Feature extraction pipeline integration

### **3. Violence Detection Logic**
- ✅ Implemented classification system:
  - 🔴 **VIOLENT**: Gun Shot → Red alert
  - ⚡ **HIGH ALERT**: Siren, Children Playing → Yellow warning
  - ✅ **NORMAL**: Other sounds → Green safe
- ✅ Real-time feedback to users
- ✅ Confidence score display

### **4. Database Integration (Optional)**
- ✅ SQLite database setup
- ✅ Store detection history
- ✅ Track statistics (total detections, violent events)
- ✅ Analytics dashboard

### **5. Deployment & Server Management**
- ✅ Local server setup (localhost:8080)
- ✅ Created deployment scripts:
  - `start_server.bat` - Windows batch file
  - `start_server_hidden.vbs` - Background service
- ✅ Prepared deployment configurations:
  - Railway deployment ready
  - Render deployment ready
  - Heroku deployment ready
  - PythonAnywhere compatible
- ✅ Created `requirements.txt` for dependencies

### **6. Testing & Documentation**
- ✅ Tested audio upload functionality
- ✅ Validated predictions across all 10 classes
- ✅ Created user documentation
- ✅ Deployment guidelines (`server_working.txt`)

### **7. UI/UX Design**
- ✅ Modern gradient interface
- ✅ Drag-and-drop file upload
- ✅ Color-coded results (Red/Yellow/Green)
- ✅ Progress bars for confidence scores
- ✅ Responsive design for mobile/desktop

---

## **Key Deliverables**
1. ✅ `app.py` - Flask web application
2. ✅ `templates/index.html` - Frontend interface
3. ✅ `requirements.txt` - Dependencies list
4. ✅ `start_server.bat` - Server launcher
5. ✅ Deployment configurations (Railway, Render, Heroku)
6. ✅ User documentation

## **Technologies Used**
- **Flask** 3.1.2 - Web framework
- **HTML/CSS/JavaScript** - Frontend
- **SQLite** - Database (optional)
- **TensorFlow/Keras** - Model loading
- **Librosa** - Audio processing
- **Werkzeug** - File handling

## **Skills Demonstrated**
- Full-stack web development
- RESTful API design
- Frontend UI/UX design
- Database management
- Cloud deployment
- Server configuration
- User experience optimization

## **Interview Questions You Can Answer**
1. How does your web application work?
2. What framework did you use for the backend?
3. How do you handle audio file uploads?
4. Explain the violence detection logic you implemented.
5. What is the difference between the 3 alert levels?
6. How did you deploy the application?
7. What database did you use for tracking detections?
8. How do you display predictions to users?
9. What cloud platforms can host your application?
10. How do you ensure fast inference time?

## **Achievements**
🏆 **Production-ready web application**  
🏆 **User-friendly interface**  
🏆 **Real-time violence detection**  
🏆 **Multi-platform deployment**  

---

# 📊 **CROSS-FUNCTIONAL COLLABORATION**

## **How Team Members Worked Together**

### **Member 1 → Member 2 & 3**
- Provided preprocessed data (`augmented_features.npz`)
- Shared feature extraction code for model input

### **Member 2 & 3 → Member 4**
- Delivered trained models (`.h5` files)
- Provided prediction interface specifications

### **Member 3 → All**
- Created comparison analysis for team understanding
- Documented model performance differences

### **Member 4 → All**
- Integrated all components into working application
- Provided user-facing demonstration platform

---

# 🎯 **INDIVIDUAL CONTRIBUTIONS SUMMARY**

## **For Interview/Presentation**

### **Member 1** (20% + 5% extra)
```
"I was responsible for data engineering and preprocessing. I handled 
the UrbanSound8K dataset, implemented mel spectrogram extraction using 
Librosa, and performed 4x data augmentation (noise injection, time 
stretching, pitch shifting) to expand our dataset from 8,732 to 34,928 
samples. My work created the foundation for model training."

Key metrics: 34,928 samples, (16,8,1) input shape, 128 mel bands
```

### **Member 2** (25% core work)
```
"I designed and trained our CNN model, which became the best-performing 
model in the project. I created a 3-block convolutional architecture 
with 956K parameters, implemented overfitting prevention techniques 
(Dropout, BatchNorm), and achieved 96.12% accuracy with 97% Gun Shot 
detection. My model is deployed in production."

Key metrics: 96.12% accuracy, 97% Gun Shot, 956K parameters, 11 MB
```

### **Member 3** (25% core work)
```
"I developed the ResNet+Attention model with advanced features like 
residual connections and attention mechanisms. I implemented 6 residual 
blocks with channel and spatial attention, achieving 94.01% accuracy. 
I also conducted comparative analysis between CNN and ResNet, creating 
comprehensive evaluation reports and identifying the optimal model."

Key metrics: 94.01% accuracy, 3.78M parameters, attention mechanism
```

### **Member 4** (25% core work)
```
"I built the full-stack web application using Flask, creating a 
user-friendly interface for violence detection. I implemented the 
prediction API, integrated both models, designed the 3-tier alert 
system (Violent/High Alert/Normal), and prepared deployment for 
Railway, Render, and Heroku. The application runs on localhost:8080 
and is production-ready."

Key metrics: Flask app, 3 models integrated, multi-platform deployment
```

---

# 🎤 **COMMON TEAM QUESTIONS**

### **Q: How did you divide the work?**
**A**: "We divided based on expertise and project pipeline:
- Member 1: Data preprocessing (input preparation)
- Member 2: CNN model (simple approach)
- Member 3: ResNet model (advanced approach)
- Member 4: Web application (user interface)

This ensured parallel work and clear ownership while maintaining collaboration through shared interfaces."

---

### **Q: What was your team's biggest challenge?**
**A**: "Our biggest challenge was choosing between CNN and ResNet+Attention. 
While ResNet had a more sophisticated architecture, our comparative analysis 
showed CNN performed better (96.12% vs 94.01%) due to our small input size 
(16×8). This taught us that complexity doesn't always mean better performance - 
matching model architecture to problem scale is crucial."

---

### **Q: How did you ensure quality?**
**A**: "We implemented multiple quality checks:
- Member 1: Validated preprocessed data quality
- Member 2 & 3: Used cross-validation and confusion matrices
- Member 4: Tested with various audio samples
- Team: Conducted peer reviews of each component
- All: Focused on the critical metric - Gun Shot detection accuracy"

---

### **Q: What would you improve if you had more time?**
**A**: "We would:
1. Add real-time streaming audio detection
2. Implement alert notification system (SMS/email)
3. Create mobile application version
4. Add more violence indicators (screaming, breaking glass)
5. Deploy on edge devices (Raspberry Pi) for distributed monitoring
6. Collect real-world data for fine-tuning"

---

# 📈 **PROJECT METRICS SUMMARY**

## **Everyone Should Know**

| Metric | Value |
|--------|-------|
| **Dataset** | UrbanSound8K (8,732 → 34,928 samples) |
| **Classes** | 10 urban sounds |
| **Train/Test** | 80/20 split (27,942 / 6,986) |
| **Input Shape** | (16, 8, 1) mel spectrogram |
| **CNN Accuracy** | 96.12% (BEST) |
| **ResNet Accuracy** | 94.01% |
| **Gun Shot Detection** | CNN 97%, ResNet 96.66% |
| **CNN Parameters** | 956,362 (11 MB) |
| **ResNet Parameters** | 3,778,735 (36 MB) |
| **Training Epochs** | 100 |
| **Deployed Model** | CNN (best performance) |

---

# 🎓 **FINAL TIPS FOR PRESENTATION**

## **For All Team Members**

1. **Know the full project** - Even if you did one part, understand the complete pipeline
2. **Know key metrics** - Accuracy, parameters, dataset size
3. **Practice your role** - Be confident explaining your specific contribution
4. **Connect your work** - Show how your part enabled others' work
5. **Be ready for cross-questions** - "Why CNN over ResNet?" should be answerable by all
6. **Show passion** - Violence detection has real-world social impact

## **Impressive Talking Points**

✅ "We achieved 97% Gun Shot detection - critical for violence prevention"  
✅ "Our CNN model is 4x more efficient than ResNet while being 2% more accurate"  
✅ "We expanded our dataset 4x using advanced augmentation techniques"  
✅ "Our web application is production-ready and deployable on multiple platforms"  
✅ "We implemented multiple overfitting prevention techniques achieving <2% train/val gap"  

---

**Document Created**: November 9, 2025  
**Project**: UrbanSound8K Violence Detection  
**Team Size**: 4 Members  
**Project Status**: ✅ Complete & Production-Ready  

---
