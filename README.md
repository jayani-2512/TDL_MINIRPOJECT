# Akkadian-to-English Machine Translation (Fine-Tuned NMT)

A Jupyter notebook that fine-tunes a Helsinki-NLP OPUS-MT model to translate Akkadian cuneiform transliterations into English — a low-resource ancient-language MT problem where clean parallel data is scarce.

## Dataset

- Competition training set: 1,561 pairs (885 retained after cleaning)
- [ORACC](http://oracc.org) (Oracc Akkadian-English Parallel Corpus): 2,117 pairs (757 retained after cleaning)
- Final merged set: 1,638 pairs → 1,511 train / 127 validation

## Model

Fine-tunes `Helsinki-NLP/opus-mt-mul-en` (143M-parameter MarianMT) using Hugging Face `transformers` (`MarianMTModel`, `MarianTokenizer`, `Seq2SeqTrainer`), `datasets`, `nltk`, and `sacrebleu` / `evaluate` for scoring.

## Preprocessing

Unicode normalization (subscripts/superscripts), bracket and determinative-token cleanup, whitespace collapsing, and quality filtering — dropping pairs with extreme length ratios, repeated phrases, or more than 40% gap markers. Dirty transliteration data was found to directly cause repetition artifacts and depress BLEU.

## Training & Decoding

- 15 epochs, batch size 32, learning rate 5e-5 with cosine scheduling, early stopping
- Repetition control: `no_repeat_ngram_size=4`, `repetition_penalty=1.3`, plus a post-processing `remove_output_repetition()` pass
- Beam search: `num_beams=8`, `length_penalty=1.1`
- Rule-based post-processing for capitalization, punctuation, and proper-name casing

## Result

Validation BLEU: **0.1298** (target: 0.50) — a reflection of how hard low-resource, noisy-transliteration MT is even after aggressive cleaning and repetition control.

## Running

Open `akkadian-to-english-translation-fine-tuned-nmt.ipynb` in Jupyter or Colab. Requires `transformers`, `torch`, `datasets`, `sacrebleu`, and `nltk`.
