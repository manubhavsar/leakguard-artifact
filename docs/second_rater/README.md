# Second-rater provenance classification

You are the second, independent rater for the label-provenance audit in
section 4.3 of the paper. Please classify each of the 71 benchmark labels in
`rating_sheet.csv` WITHOUT looking at `outputs/phase47/label_provenance.json`,
`docs/DECISIONS.md` or the paper's provenance paragraph. The point is an
independent judgement, so the first rater's answers are deliberately absent.

For each row, read the documentation excerpt (open the OpenML page
`https://www.openml.org/d/<data_id>` if the excerpt is cut off) and put ONE
letter in `YOUR_CLASS`, plus a one-sentence reason quoting the documentation
where you can.

| Class | Meaning |
|---|---|
| **E** | Externally recorded: the label came from an instrument, a human annotator, an administrative record, or an outcome observed independently of the feature columns. |
| **D** | Derived from a feature column: the documentation says the label is computed from a column that is also a feature. |
| **T** | Deterministic task label: the label is a deterministic function of the features by design, and learning that function is the task (for example a simulator's output from its own inputs). |
| **R** | Relabelled downstream: someone other than the data collector redefined or binned the label. |
| **S** | Synthetic: features and label were generated together. |
| **U** | Undocumented: the documentation gives no provenance for the label. |

When two classes seem to fit, pick the one the documentation states most
directly, and say so in the reason. Rows with no OpenML description are
scikit-learn datasets; use the scikit-learn documentation or the UCI page.

When you are done, save the file and run
`python docs/second_rater/kappa.py`. It computes Cohen's kappa against the
first rating and lists every disagreement for discussion.
