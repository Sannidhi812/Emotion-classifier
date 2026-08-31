# Emotion-Aware Text Classification & Response Generation

A deep learning system that detects **six emotional states from short text messages** and uses the predicted emotion to generate a supportive response.

The project explores how emotion classification can go beyond simple positive/negative sentiment analysis and support more nuanced understanding of text in applications such as digital well-being and conversational systems.

## What It Does

The system takes a short text message and:

1. Preprocesses and tokenizes the text
2. Predicts one of six emotions - **anger, fear, joy, love, sadness, or surprise**
3. Produces a confidence score for the prediction
4. Uses the detected emotion to guide an LLM-generated response
5. Applies safety checks before and after response generation

## Models

We experimented with multiple model architectures to understand the trade-offs between performance, efficiency, and complexity.

**EmotionRNN**
A custom two-layer LSTM trained from scratch on approximately **422K emotion-labeled samples**.

**SentimentRNN**
A binary sentiment classifier developed to compare emotion classification with traditional positive/negative sentiment analysis.

**DistilBERT**
A pretrained Transformer fine-tuned on the emotion classification task as a modern baseline.

**Llama-3.2-1B**
A quantized language model used to generate short responses based on the predicted emotional state.

## Results

**EmotionRNN achieved ~94% test accuracy** on the six-class emotion classification task.

The model performed particularly well on emotions such as **joy, love, and sadness**, while most errors occurred between semantically similar emotions such as fear and sadness.

DistilBERT achieved approximately **78% validation accuracy** on a smaller 4,000-sample subset, providing a useful comparison between a custom LSTM trained on the full dataset and a pretrained Transformer.

The sentiment classifier achieved approximately **52% test accuracy**, highlighting the impact that noisy or ambiguous labels can have on model performance.

## Data

The primary dataset contained approximately **422,000 emotion-labeled sentences** across six categories:

**Anger · Fear · Joy · Love · Sadness · Surprise**

The preprocessing pipeline included:

* Text normalization and cleaning
* Word-level tokenization
* Vocabulary construction
* Integer encoding
* Sequence padding/truncation
* 80/10/10 train-validation-test split
* PyTorch TensorDatasets and DataLoaders

The final vocabulary contained approximately **76K unique tokens**.

## Safety Layer

Because the system was designed with emotional-support use cases in mind, we incorporated a multi-layer safety mechanism.

The pipeline:

* Screens incoming text for high-risk self-harm language
* Stops automated generation when a high-risk signal is detected
* Screens generated responses before returning them
* Uses a confidence threshold to avoid overly specific responses when the classifier is uncertain

This creates a modular architecture where **classification, safety, and response generation can be improved independently.**

## Tech Stack

**Python · PyTorch · Hugging Face · LSTM · DistilBERT · Llama · NLP · Deep Learning**

## What I Learned

This project helped us explore the trade-offs between **training models from scratch and leveraging pretrained architectures**, while also showing how a classification model can become part of a larger AI application.

One of the biggest takeaways was that **model performance is closely tied to data quality**. Our emotion dataset produced strong and stable results, while the sentiment dataset demonstrated how ambiguous or noisy labels can significantly limit performance.

It also gave us experience building an end-to-end NLP pipeline — from raw text preprocessing and model training to evaluation, safety checks, and LLM-powered response generation.
