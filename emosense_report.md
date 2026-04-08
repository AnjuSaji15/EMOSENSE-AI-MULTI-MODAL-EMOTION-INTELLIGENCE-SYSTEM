# EmoSense AI: Multi-Modal Emotion Intelligence System

## 1. Introduction

### 1.1 Problem Statement
In modern digital communication, understanding the emotional context behind text and speech is a significant challenge. Traditional sentiment analysis (positive/negative) is often insufficient for capturing the nuance of human feelings like frustrated anger, fearful anxiety, or genuine joy. There is a need for a system that can accurately classify emotions across different mediums (text and audio) to provide deeper insights into human interaction.

### 1.2 Motivation
The motivation behind **EmoSense AI** is to bridge the gap between human emotional expression and machine understanding. By leveraging state-of-the-art transformer models and robust speech-to-text systems, we can create tools for mental health monitoring, customer service optimization, and accessible communication for individuals with social-emotional processing challenges.

### 1.3 Scope of the Project
- **Text Analysis**: Real-time emotion detection from user-inputted text.
- **Speech Intelligence**: Integration with OpenAI's Whisper model for transcribing and analyzing voice recordings.
- **Data Visualization**: Dynamic charts (Recharts) and "Sentence Heatmaps" to visualize emotional shifts within a conversation.
- **Persistent History**: A centralized database to track emotional trends over time.

---


## 2. Objectives
1. To implement a high-performance **FastAPI** backend capable of handling multi-modal AI inference.
2. To utilize the **DistilRoBERTa** model for fine-grained 7-label emotion classification (Joy, Sadness, Anger, Fear, Surprise, Disgust, Neutral).
3. To integrate **OpenAI Whisper** for accurate speech-to-text transcription.
4. To develop a modern, responsive **Next.js** frontend with real-time visualization of emotional data.
5. To provide a statistical dashboard for analyzing long-term emotional patterns.

---

## 3. System Requirements

### 3.1 Software Requirements
- **Operating System**: Windows 10/11, macOS, or Linux.
- **Backend Environment**: Python 3.9+ with FastAPI, Uvicorn, and Hugging Face Transformers.
- **Frontend Environment**: Node.js 18+ with Next.js 16 and React 19.
- **Database**: SQLite3 (embedded).
- **AI Libraries**: `torch`, `transformers`, `openai-whisper`.

### 3.2 Hardware Requirements
- **CPU**: Quad-core processor (Intel i5 or AMD Ryzen 5 or higher).
- **RAM**: Minimum 8GB (16GB recommended for running AI models locally).
- **Storage**: At least 2GB of free space for model weights and environment.
- **Optional**: NVIDIA GPU with CUDA support for faster inference.

---

## 4. Methodology

### 4.1 Data Loading and Inspection
The system utilizes pre-trained weights from the `j-hartmann/emotion-english-distilroberta-base` model. During the initialization phase, the backend loads the model into memory. We inspect the label mapping which includes seven categories: `joy`, `sadness`, `anger`, `fear`, `surprise`, `disgust`, and `neutral`.

### 4.2 Data Preparation and Label Mapping
Input data (text or speech) is cleaned and pre-processed. For speech, audio files are converted into a format compatible with Whisper. For text, we truncate inputs to a maximum of 512 tokens to comply with the DistilRoBERTa model's architecture.

### 4.3 Feature and Label Extraction
The `transformers` pipeline extracts high-dimensional features from the input text. These features are then passed through the classification head of the model to generate logic scores for each emotional label.

### 4.4 Tokenisation and Padding
We use the **RoBERTa Tokenizer**. Text is converted into numerical IDs, adding special tokens (`<s>`, `</s>`) and padding shorter sequences to maintain a uniform input shape for the neural network.

### 4.5 Train-Test Split (Inference Logic)
While the model is pre-trained, the "Sentence Heatmap" logic implements a form of data splitting. Large blocks of text are split into individual sentences, analyzed independently, and then re-aggregated to show emotional transitions.

### 4.6 Model Construction
The system follows a **Microservices-inspired Architecture**:
- **Layer 1**: Frontend UI (React Components).
- **Layer 2**: API Gateway (FastAPI).
- **Layer 3**: Inference Engine (PyTorch + Hugging Face).

### 4.7 Training and Validation
The primary model (`DistilRoBERTa`) was trained on a diverse dataset of 58,000+ social media posts and dialogues. Our implementation validates the model through real-time inference tests and confidence score monitoring.

### 4.8 Model Evaluation
In our tests, the model demonstrates high precision in identifying `joy` and `sadness` while maintaining a robust "neutral" baseline for standard communication. Confidence scores (0-100%) are provided for every analysis to ensure transparency.

### 4.9 Artifact Saving
The system saves every analysis "artifact" (transcript, dominant emotion, confidence, and timestamp) into an `emosense.db` SQLite file for later retrieval.

---

## 5. Workflow

```mermaid
graph TD
    A[User Input: Text or Audio] --> B{Input Type?}
    B -- Text --> C[FastAPI: /analyze/text]
    B -- Audio --> D[Whisper: Transcription]
    D --> E[FastAPI: /analyze/speech]
    C --> F[Emotion Model: DistilRoBERTa]
    E --> F
    F --> G[Result: Emotions & Heatmap]
    G --> H[(SQLite Database)]
    G --> I[Frontend: Visualization]
    I --> J[Charts & Sentiment Badges]
```

---

## 6. Implementation

### Backend: FastAPI & AI Models
```python
# main.py highlight
@app.post("/analyze/text")
async def analyze_text(req: TextReq):
    emotions, dominant, sentiment, confidence = run_emotion(req.text)
    heatmap = sentence_heatmap(req.text)
    save("text", req.text, None, emotions, dominant, sentiment, confidence)
    return {"emotions": emotions, "dominant_emotion": dominant, "sentiment": sentiment, 
            "confidence": confidence, "heatmap": heatmap}
```

### Frontend: Next.js Component
```tsx
// SpeechTab.tsx highlight
async function runAnalysis(file: File) {
  setLoading(true);
  try {
    const response = await analyzeSpeech(file);
    setResult(response);
  } catch (err) {
    setError("Analysis failed.");
  } finally {
    setLoading(false);
  }
}
```

---

## 7. Screenshots
> [!NOTE]
> Below are placeholders for the primary interface sections.

### 7.1 Home Layout (Text Analysis)
The home screen features a clean, glassmorphic design where users can input text and see a real-time breakdown of 7 different emotions with a colored heatmap.

### 7.2 Speech Intelligence
Users can record audio directly in the browser. The system shows a pulsating recording animation and then displays the transcription alongside emotional insights.

### 7.3 Data Statistics
The Stats tab displays a summary of all processed data, including the total count of analyzed items and a distribution chart of dominant emotions.

---

## 8. Conclusion
**EmoSense AI** successfully demonstrates the power of combining modern AI models to solve the problem of emotional understanding. By integrating speech and text intelligence into a unified web platform, it provides a tool that is both accessible and highly insightful. Future improvements could include multi-language support expansion and real-time video emotion analysis.
