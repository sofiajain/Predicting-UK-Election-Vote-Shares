# Beyond the Ballot: A Multimodal Deep Learning Approach to Predicting UK Election Vote Shares

## Overview
This project investigates whether a candidate's campaign tweets and portrait photograph can predict their electoral performance in the 2024 UK General Election without polling data. We frame this as a binary classification task: predicting whether a candidate received more or less than 5% of the vote share, using a multimodal deep learning approach. We use Small BERT for the text branch, a ResNet50 with Squeeze-and-Excitation attention for the image branch, and several fusion architectures that combine both modalities. The text-only model achieves the strongest performance with an AUC of 0.811 and macro F1 of 0.650. No fusion approach outperforms the text branch alone, with fusion AUC values ranging from 0.736 to 0.797, improving upon the image-only baseline but not the text-only model. These results suggest that campaign language is a far stronger predictor of electoral viability than candidate appearance. Multimodal fusion models does not improve prediction over the dominant text modality, particularly when the combined dataset is small and imbalanced.

## Data
- **Election Results:** 2024 UK General Election results by candidate (Kaggle)
- **Candidate Images:** Democracy Club candidates dataset (portraits, party affiliation, person ID)
- **Campaign Text:** Enriched multimodal social media dataset of the 2024 UK General Election campaign (Barrie et al., 2025)
- **Final Dataset:** 712 unique candidates with complete image, text and vote-share data (596 above 5%, 116 below 5%)
- See `Data Files/` for source links and raw data

## Methods
- **Text Branch:** Small BERT (TensorFlow Hub), 4 transformer layers, ~29M parameters, fine-tuned on candidate-level tweet aggregations
- **Image Branch:** ResNet50 pretrained on ImageNet + Squeeze-and-Excitation attention, fine-tuned on candidate portraits
- **Fusion Architectures:** Late Fusion MLP, Logistic Regression, Random Forest, Gradient Boosting, Gated Fusion, Tensor Fusion Network (TFN)
- **Class Imbalance Handling:** sklearn balanced class weighting across all models

## Repo Structure
| File | Description |
|---|---|
| `UK_Vote_Shares_Code.ipynb` | Main analysis notebook (data pipeline, model architectures, training, evaluation) |
| `UK_Vote_Shares.pdf` | Full report |
| `Data Files/` | Raw datasets and source links |

## Built With
`Python` · `TensorFlow / Keras` · `TensorFlow Hub (Small BERT)` · `scikit-learn` · `pandas` · `NumPy`

## Key Takeaways
- Text-only model (Small BERT) was the strongest performer overall: AUC 0.811, macro F1 0.650
- Image-only model (ResNet50 + SE) performed much weaker: AUC 0.655
- No fusion model beat the text-only model, though all fusion models improved on the image-only baseline (AUC 0.736–0.797)
- Fusion models achieved comparable accuracy to text-only but notably lower macro F1 (0.499–0.603 vs. 0.650), showing they leaned more heavily on majority-class predictions
- Findings suggest campaign language carries substantially stronger electoral signal than candidate appearance and that fusing a weaker modality with a small, imbalanced dataset can dilute rather than enhance prediction

*For full methodology, architecture details and discussion see `UK_Vote_Shares.pdf`.*
