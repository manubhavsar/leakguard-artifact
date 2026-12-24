# Related work — verified from primary sources

Every entry here was read from the actual paper, not from an abstract or a
secondhand summary. Numbers are quoted as the authors define them, because an
earlier internal summary misdescribed two of the citations it used, and a reviewer will
check.

## The direct lineage: predicting TED viewer ratings

### Weninger, Staudt & Schuller (2013)
*Words that Fascinate the Listener: Predicting Affective Ratings of On-Line
Lectures.* Int. J. Distance Education Technologies 11(2), 110–123.
Open access via Augsburg OPUS.

843 TED transcripts. Per-tag binary classification: is this tag's frequency
above average for this talk? Text features only, Weka classifiers.

**The numbers, stated correctly.** 74.9% and 60.3% are **UAR** (unweighted
average recall) — means across *positively associated* tags and across
*negatively associated or neutral* tags respectively. Best single tag was
'beautiful' at 77.6% UAR; worst was 'confusing' at 56.8%. The 80.7% figure
sometimes quoted is the best single-tag *accuracy*, not an overall result.
Evaluated on a **single held-out test set, not cross-validation**.

Our stratified, speaker-disjoint k-fold protocol is therefore stricter than
theirs — worth one sentence, not a boast.

Source of the positive/negative valence split we use in the composite.

### Tanveer, Hasan, Gildea & Hoque (2019a)
*A Causality-Guided Prediction of the TED Talk Ratings from the
Speech-Transcripts using Neural Networks.* arXiv:1905.08392.

2,231 talks, 5.57M ratings. Filters: published ≥6 months before crawl, no
music/dance/performance keywords, ≥450 words. Scales rating counts by total
ratings, which drops mean correlation with total views from 0.56 to −0.03, then
binarises at the median. LSTM and TreeLSTM, average F-score 0.77.

We reproduced that de-confounding independently: 0.545 → 0.085 (mean absolute,
hence not near-zero). Our ≥450-word and performance filters follow this paper.

### Tanveer, Hassan, Gildea & Hoque (2019b)
*Predicting TED Talk Ratings from Language and Prosody.* arXiv:1906.03940.

2,200+ talks with transcripts **and prosody**. Audio aligned by forced alignment
(FAVE-align); PRAAT for pitch, loudness and first three formants at 10 Hz,
z-normalised per talk, cropped per sentence, fed to a 1D CNN. Average **AUC
0.83** across the 14 ratings.

Our primary numeric reference. Their pipeline is **not reproducible today**:
their data drop is gone, `LIUM/tedlium` was removed from HuggingFace, and the
alignment step cannot be re-run. That gap is one of our contributions.

### Kerz, Qiao & Wiechmann (2021)
*Language that Captivates the Audience: Predicting Affective Ratings of TED
Talks in a Multi-Label Classification Task.* WASSA 2021, pages 13–24.

2,392 talks after removing multi-speaker and music talks. Ratings normalised
**per million views**, binarised at the median per category. 119 features in five
families — syntactic complexity, lexical richness, register-based n-grams,
information-theoretic, LIWC-style — via CoCoGen sliding windows, fed to an RNN.
**5-fold CV**, mean accuracy 69% across the 14 categories (persuasive 77%,
long-winded 62%). LIWC-style features ranked first for 8/14 categories, n-grams
for 3/14.

We tested their per-million-views normalisation against Tanveer's
share-of-ratings on our own data and chose share-of-ratings, because
per-million-views scores better against views (0.073 vs 0.085) but markedly worse
against talk age (0.235 vs 0.144). We avoid LIWC deliberately: it is proprietary,
and the pipeline has to stay reproducible.

### Segal, Lary, Schmaelzle & Ben-Zion (2026)
*Computational Analysis of Speech Clarity Predicts Audience Engagement in TED
Talks.* arXiv:2604.04583.

1,239 transcripts (2006–2013). Each scored across **50 independent LLM runs** on
clarity of explanation and structure/logical flow, 1–10. Prompt run on GPT-4o,
with Gemini and Claude for cross-model consistency. Outcome: **YouTube likes and
views**, controlling for duration, topic and scientific status. Clarity β = .339
(likes), .314 (views); ΔR² ≈ .095; full model R² = 29% likes, 22.5% views.
Clarity **outperformed traditional readability metrics**.

Directly motivates our LLM clarity feature. Two caveats we should state: their
outcome is likes and views, which carry exactly the popularity signal our
share-of-ratings label removes by construction; and TED talks are pre-selected
for quality, so clarity scores show a **ceiling effect** (our own Gemini run puts
almost every talk at 7–10) that the paper does not discuss.

## Audience engagement measured directly

### Curtis, Jones & Campbell (2015)
*Effects of Good Speaking Techniques on Audience Engagement.* ICMI 2015.
DOI 10.1145/2818346.2820766.

9 hours of talks from an international speech conference (May 2014), with
**separate video of the presenter and of the audience**. Annotators rated 30-second
speaker segments 1–8 on "This is a good speaker who is able to capture the
attention of the audience and bring the presentation to life", with slides
cropped out so judgements rested on delivery. Separately, annotators watched the
**audience** video to label engagement on a 4-point scale.

Features: pitch and intensity (max, range, mean, SD), head movement, speaker
motion; audience motion, frontal-face counts, attendance. Ordinal Class
Classifier (Frank & Hall) in Weka, 10-fold CV. Speaker rating: **52%** over
8 classes, **73%** over 4. Audience engagement: **68%** from speaker cues,
**70%** adding audience visual features.

Three reasons this matters to us:

1. **It justifies ordinal treatment.** They use an explicitly ordinal classifier
   rather than plain multiclass. This is the published precedent for our planned
   QWK and MAE reporting.
2. **A third operationalisation of "engagement".** Curtis measures
   annotator-perceived audience response from audience video; Tanveer and we use
   viewer rating proportions; Segal uses YouTube likes. These are three different
   constructs and the literature does not treat them as interchangeable. Our
   limitations section should say so plainly.
3. **Two methodological weaknesses to contrast against, carefully.** Each segment
   was **annotated once**, so no inter-rater agreement can be computed. And the
   paper reports plain 10-fold CV over 30-second segments drawn from a small set
   of talks, with no mention of grouping folds by talk — if segments from one talk
   fell on both sides of a fold boundary, talk identity would leak and the 68–70%
   figures would be optimistic. We cannot confirm this from the text, so it should
   be raised as an open question about comparability, not asserted as an error.
   It is precisely the failure mode we tested for and ruled out in our own setup
   (speaker-disjoint folds, −0.15 pp).

Also relevant: they show audience *visual* features add ~2 pp. We have no visual
modality, which belongs in our limitations.

## Positioning and surveys

### Liang, Siyan, Rackauckas & Hirschberg (2026)
*A Survey of Automated Presentation Coaching: Systems, Methods, and Open
Challenges.* arXiv:2606.27380.

Five-dimension taxonomy: segmental pronunciation, lexical stress, suprasegmental
prosody, pacing, content faithfulness. Systems grouped as pronunciation tutors,
fluency/prosody coaches, multimodal trainers, and conference Q&A practice tools.
Open challenges include scarcity of annotated presentation corpora, accent-fair
feedback across L1 backgrounds, and low-latency diagnostics.

Use this taxonomy to state explicitly which dimensions our system covers
(prosody, pacing, content) and which it does not (segmental pronunciation,
lexical stress, anything visual).

## Datasets evaluated and rejected

| Dataset | Why not |
|---|---|
| 3MT_French (Biancardi et al., 2024) | 248 presentations, CC BY 4.0, and it annotates **audience engagement** directly — the closest construct match available. French, so our English text features cannot transfer; usable only as an audio-only cross-lingual check. Optional stretch goal. |
| SOPHIAS (2026) | 50 student presentations, but requires a signed Data Usage Agreement, is 385 GB, and rates Content/Design/Performance rather than audience engagement. |
| ROC Speak | 817 videos, 158 participants, 25,665 peer ratings — but the released repository contains **only rating tables and interaction networks**. No audio, video or transcripts. Unusable here. |
| CMU-MOSEI | Sentiment and emotion intensity, not engagement. |
| RAVDESS, CREMA-D | Actors performing prescribed emotions. Construct mismatch (emotion ≠ engagement) and domain mismatch (acted studio speech ≠ presentation). This pairing is what invalidated the previous version of this project. |
| MSP-Podcast | Emotion, not engagement. |
| LibriSpeech | Read audiobooks, ASR benchmark, no engagement labels. |

Note on the last three rows: emotion-recognition *features* are kept and used —
eGeMAPS is the standard feature set from that literature. It is the emotion
*labels* that cannot stand in for engagement.
