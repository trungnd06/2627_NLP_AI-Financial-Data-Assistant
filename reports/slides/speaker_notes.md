# Speaker notes: 19 slides, about 15 minutes

Every member presents (course requirement). Replace `[Member n]` with real names in `slides.tex` (`\presAuthor`) and here.
Each line below is what to *say*; the slide carries the numbers.

| Part | Slides | Speaker | Time |
| --- | --- | --- | --- |
| Problem, system, data | 1–4 | [Member 1] | 3:00 |
| RQ1 Text-to-Pandas | 5–10 | [Member 2] | 4:30 |
| RQ2 early warning | 11–15 | [Member 3] | 4:30 |
| Demo, limitations, conclusion | 16–19 | [Member 4] | 3:00 |

## [Member 1]

1. **Title.** "We built an assistant that answers Vietnamese questions about listed companies' financial statements, and we tested whether industry-aware sequential patterns give early risk warnings."
2. **Problem.** Read one example question aloud. Stress what makes it hard: period ("năm 2024" needs four quarters), industry, metric synonyms, missing accents. State RQ1 and RQ2.
3. **Overview.** Follow the figure left to right: data, then parser → code → sandbox (top), then windows → states → patterns → model (bottom), and both feed the web app. "One package serves the notebooks, the evaluation and the app."
4. **Data.** 519 firms in four groups. Explain why: picking only troubled firms inflates results, so we added matched controls from the same industry and the whole market. Mention the 45-day availability proxy (so this is a backtest) and the 2024Q2 source gap, which we disclose rather than hide.

## [Member 2]

5. **Section.**
6. **QueryFrame.** Walk through the frame row by row, then the generated code (this is the system's real output). Then accent folding, longest match, and the three non-answer actions.
7. **Generators and sandbox.** Five methods behind one interface; the LLM ones add schema, then dictionary, then examples and repair (ideas from DIN-SQL and DAIL-SQL). Safety: allow-list, separate process, no network, no keys.
8. **Benchmark.** Split by template family so test templates are unseen. Gold code is independent, and scoring compares executed results. We also wrote 36 stress questions that were frozen before scoring.
9. **Results.** "100% on templates is an upper bound because we wrote both. The honest number is 91.7%." Then the ablation: removing the synonyms costs 28–40 points, which is significant. "The domain dictionary is the NLP contribution that matters."
10. **Errors.** Read the three failures and the lesson.

## [Member 3]

11. **Section.**
12. **Task.** Point at the timeline: a four-quarter window, a decision when quarter t becomes available, and a label for quarter t+1 (loss and negative CFO). This is a warning before the quarter ends. Splits are by time, and everything was frozen before we looked at test.
13. **States and patterns.** Three bits per quarter. "Industry-aware" means the debt and margin thresholds come from the firm's own industry, so a property developer is not judged like a software firm. Read the top pattern: margin low, then margin low and debt high, with a growth rate of 6.6.
14. **Results.** Every learned model is above persistence. Four-quarter history gives 0.165 against 0.059 at a 5% base rate, with the CI shown.
15. **Negative result.** "Our own method did not add predictive value." Give the reasons: the tokens repeat information already in the history, and the patterns have low support. The small validation gain was noise. The patterns stay useful as explanations in the warning cards.

## [Member 4]

16. **Demo.** Either play the video or describe the screenshots: the chips show what was understood, and there are tabs for the code and sources, a coverage note, and the warning card with the state chain and factors.
17. **Limitations.** Read them plainly. These scores are not investment advice.
18. **Conclusion.** Three findings, then the next steps (expand Gemini evaluation, fill 2024Q2, use real publication dates).
19. **Q&A.** Likely questions and short answers:
   - *Why not just use an LLM?* It is implemented (hybrid/llm_*). The rules make answers deterministic and auditable, and the LLM handles phrasings the rules cannot parse.
   - *Why PR-AUC?* At a 5% positive rate, ROC-AUC looks good even for weak models. PR-AUC measures alert quality.
   - *Is 100% overfitting?* Yes, it is an upper bound on templates, which is why we built the stress set.
   - *Why did the patterns not help?* They are thresholds of features already in H. See slide 15.
