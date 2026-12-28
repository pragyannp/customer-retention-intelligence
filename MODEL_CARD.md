# Model card

**What it does.** For a customer of a telephone company it gives the chance of leaving next month, the range of this chance, and whether a call with an offer is worth its price.

**What it is.** A Cox model for months, with one clock since the contract began and one since the handset was bought, a straight index, and a Recursive Feature Machine that remembers 6,000 customers and has learnt the weights of 72 questions from its own slopes. The likelihood is corrected for a sample in which half of the customers have left. Platt's line sets the level. All settings are in `src/retention_intelligence/settings.py`, and how they were found stands in `reports/tuning.csv`.

**What it learnt from.** 60,000 customers of an American telephone company, about 2001, seen in one month. 20,000 more set the level and the cut. Leaving is one yes or no for every customer, and the file doesn't say on which day it happened.

**How well it does**, on 20,000 customers it had never seen:

| Model | AUC | Log loss | Leavers in the riskiest tenth, times the average |
|---|---|---|---|
| Cox with two clocks, the model to beat | 0.667 | 0.6490 | 2.31 |
| Random forest | 0.686 | 0.6360 | 2.58 |
| **Cox with the feature machine** | 0.690 | 0.6346 | 2.67 |
| Boosted Cox | 0.696 | 0.6288 | 2.78 |

- **Ranking.** AUC 0.690 (0.682 to 0.696). A boosted model ranks better by 0.007.
- **Level.** Over fifteen groups, promised and real shares differ by 1.4 points in the file, where half have left.
- **Doubt.** The log hazard of a typical customer is known to about ±0.5, nine times in ten. A customer with 2% may have 1.2% or 3.3%.
- **Threshold.** A call pays from a chance that depends on the bill. With offers as good as hoped 1.6% of the customers are called.

**For whom it works how well**

| Question | Group | Customers | AUC | Left, promised | Left, in the file |
|---|---|---|---|---|---|
| Age of the contract | 6 to 9 months | 2,877 | 0.705 | 32.5% | 32.9% |
| Age of the contract | 10 to 13 | 4,850 | 0.664 | 57.6% | 57.4% |
| Age of the contract | 14 to 24 | 7,408 | 0.661 | 51.1% | 51.3% |
| Age of the contract | 25 to 36 | 3,788 | 0.674 | 49.7% | 49.4% |
| Age of the contract | Over 36 | 1,077 | 0.720 | 47.3% | 47.2% |
| Age of the handset | Under 6 months | 3,763 | 0.698 | 42.1% | 41.0% |
| Age of the handset | 6 to 9 | 4,463 | 0.702 | 38.1% | 38.3% |
| Age of the handset | 10 to 13 | 4,747 | 0.637 | 58.5% | 59.4% |
| Age of the handset | 14 to 24 | 5,264 | 0.650 | 53.3% | 53.3% |
| Age of the handset | Over 24 | 1,763 | 0.634 | 58.7% | 58.5% |
| Bill | Lowest quarter | 5,000 | 0.683 | 52.3% | 52.4% |
| Bill | Second | 5,032 | 0.722 | 47.9% | 48.2% |
| Bill | Third | 4,968 | 0.692 | 49.0% | 49.2% |
| Bill | Highest quarter | 5,000 | 0.655 | 49.0% | 48.5% |

It is weakest for customers with an old handset, and strongest for those with a very old or a very young contract.

**What is assumed, since the data doesn't say it.** 2% of the customers leave in a month, 38.7% of a bill is margin, a saved customer counts for twelve months, an offer is 10% off the bill, a call costs $5, and it multiplies the hazard by 0.8. Real calls in Belgium came to 0.92 (0.74 to 1.16). Notebook 5 changes these assumptions.

**Don't use it for**

- the claim that a call would help. The telephone data can't say it, only an experiment can.
- people who have been customers for less than six months. There are none in the data.
- another country, another company or another decade without learning again.
- refusing service, or making it worse for somebody. It was made to find out who deserves a better offer.
- saying why somebody leaves. The explanations are about the model and not about the person.

**Fairness.** Ethnic group, marital status and children are in the original file and are never read. The web service refuses a request that brings one of them. I haven't tested whether other answers, such as the area, remember them.

**When to stop trusting it.** If other customers come than before (PSI above 0.25), or if so many leave, or so few, that it would happen in fewer than one month in a hundred. Then nobody is called until the reason is found.

**Before real use** it needs the company's own costs, its true share of leavers, a lawyer who knows what a company may do with such data, and the A/B test that is planned in notebook 5 and hasn't been run.
