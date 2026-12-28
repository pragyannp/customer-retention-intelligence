# Customer retention intelligence

**Who is about to leave, and who would stay if asked?**

Two customers are about to say goodbye to their telephone company. One has made up their mind, and a call would only remind them to pack. The other is annoyed, a little lonely with their old handset, and one friendly offer would keep them. On a list of the riskiest customers both stand side by side, so most companies call both and spend five dollars on each. And they forget a third one, who was happy, had forgotten that the contract is over, and now gets a call that reminds them of it.

So **who leaves** and **who listens** are two different questions, each with a test of its own: the AUC for the first, the **Qini curve** for the second. This project asks both. In its centre stands something younger than trees and boosting: a **Recursive Feature Machine**. It learns, looks at how strongly its own answer moves with every question, turns up the questions that matter, and learns again. I put it into two places where I found nobody who had put it before: into the **hazard of a Cox model**, which says who leaves and when, and into an **R-learner**, which says for whom an offer changes anything (the CATE). A border from the costs then decides who is worth a call, and a **value at risk** says how bad a bad year can get.

It learns from 100,000 customers of a telephone company, two real experiments by e-mail, 11,896 customers of whom some were called by their provider and some weren't, and one airline that doesn't exist.

![How it is built](reports/figures/71_how_it_is_built.png)

*In a hurry? Read [what the machine adds](#what-the-machine-adds), then [who listens](#who-listens). The equations are happy to wait for a rainy Sunday.*

## What the machine adds

### Who leaves

All models got the same answers and the same 60,000 customers to learn from. The exam are 20,000 others. A coin has an AUC of 0.5.

| Model | AUC (95% range) | Leavers in the riskiest tenth, times the average |
|---|---|---|
| A count by age of contract and handset | 0.611 (0.604 to 0.618) | 1.66 |
| Logistic regression | 0.667 (0.660 to 0.674) | 2.32 |
| Cox with two clocks, the model to beat | 0.667 (0.660 to 0.674) | 2.31 |
| The same with bends (splines) | 0.677 (0.669 to 0.684) | 2.47 |
| Neural network | 0.677 (0.669 to 0.684) | 2.45 |
| Random forest | 0.686 (0.678 to 0.693) | 2.58 |
| Cox with an ordinary kernel | 0.686 (0.679 to 0.693) | 2.57 |
| **Cox with the feature machine** | **0.690** (0.682 to 0.696) | **2.67** |
| XGBoost | 0.696 (0.688 to 0.703) | 2.74 |
| Boosted Cox | 0.696 (0.689 to 0.703) | 2.78 |

### Who listens

A clothing shop sent an e-mail for women's clothes to half of 42,693 customers, by lot. The Qini coefficient says how much better than lots a model chooses whom to write to: 0 is as good as lots.

| Whom to write to first | Women's e-mail: Qini (95% range) | Men's e-mail: Qini (95% range) |
|---|---|---|
| Those most likely to stay away (risk alone) | 0.00 (-0.17 to 0.20) | -0.38 (-0.58 to -0.21) |
| Two boosted models (T-learner) | 0.59 (0.41 to 0.79) | 0.07 (-0.12 to 0.29) |
| Crossed boosted models (X-learner) | 0.65 (0.49 to 0.84) | 0.15 (-0.03 to 0.34) |
| Causal forest | 0.65 (0.49 to 0.84) | 0.08 (-0.11 to 0.28) |
| Uplift regression, chosen by the Qini curve | 0.66 (0.46 to 0.84) | 0.33 (0.15 to 0.53) |
| **Causal feature machine** | **0.67** (0.52 to 0.86) | **0.17** (-0.00 to 0.35) |
| A straight line in the same R-learner | 0.72 (0.56 to 0.91) | 0.18 (-0.01 to 0.38) |

![Ask those who listen, and not those who are silent](reports/figures/51_qini.png)

What I take home from these tables, the uncomfortable parts included:

- **The machine beats every model without trees, and the random forest by a hair.** Against the Cox model with its clocks it wins 0.022 in AUC (0.018 to 0.027), and that is about three quarters of what boosting wins.
- **Boosting still ranks a little better**, by 0.007 (0.004 to 0.009), and it did so with 1,000 customers as well as with 60,000. I keep the machine in the centre for what boosting doesn't bring along: a range for every single customer, one matrix that says what it looks at, and the same few lines for both questions. If a company only wants the ranking, it should take the boosted Cox, which is in this repository too.
- **Risk is the wrong list for an offer.** For the women's e-mail it chooses no better than lots, and for the men's e-mail clearly worse. This is the most important result here, and it doesn't hang on my machine.
- **For the effect a straight line does just as well.** There are only nine answers about each customer, and one of them matters far more than the others. A Ferrari doesn't help in a traffic jam.

## The model in equations

**The machine.** It remembers a few thousand customers $c_j$ and compares everybody with them, question by question, with a weight $w_k$ for each question.

```math
f(x)=\sum_{j=1}^{m}\beta_j\,\exp\Big(-\frac1L\sum_kw_k\,|x_k-c_{jk}|\Big),\qquad w_k\leftarrow\sqrt{\frac1n\sum_i\Big(\frac{\partial f}{\partial x_k}(x_i)\Big)^2}
```

The second equation is the trick. The new weights are the diagonal of the average gradient outer product, $G=\frac1n\sum_i\nabla f(x_i)\nabla f(x_i)^\top$, so the machine learns which questions matter by looking at its own slopes. No tree, no layer, no bagging and no boosting.

**First place: the hazard.** Cox (1972) lets every customer multiply a common hazard. We see one month of everybody's life, and over a month the hazard adds up to $e^\eta$. Two clocks run beside each customer, one since the contract began and one since the handset was bought, with a free number for every month.

```math
\Pr(\text{leaves}\mid x)=1-e^{-e^{\eta(x)}},\qquad \eta(x)=\alpha_{\text{contract}}+\gamma_{\text{handset}}+\beta^\top x+f(x)
```

**The file isn't the world.** Half of the customers in the file have left, whereas in the world it is about 2% a month. So the likelihood is written for the file, and $\eta$ speaks about the world:

```math
q=\sigma\big(\log r+\log(e^{e^{\eta}}-1)\big),\qquad \ell(\eta)=-\sum_i\big[y_i\log q_i+(1-y_i)\log(1-q_i)\big]
```

**And Bayes?** He was there all the time. The penalty on $f$ is a Gaussian process prior, so the matrix that Newton's method has inverted anyway is also the doubt about every single answer (Laplace's approximation):

```math
\eta(x)\mid\text{data}\approx\mathcal N\big(\hat\eta(x),\ \phi(x)^\top(\Phi^\top H\Phi+\Omega)^{-1}\phi(x)\big)
```

**Second place: the effect of an offer.** The CATE is $\tau(x)=\mathbb E[Y(1)-Y(0)\mid x]$. Nobody ever sees both $Y(1)$ and $Y(0)$ of one person. The R-learner (Nie and Wager, 2021) first takes away what a customer does anyway, $m(x)$, and what the lottery did, $e(x)$. What is left can only come from the offer:

```math
\hat\tau=\arg\min_\tau\ \sum_i\Big(\big(y_i-\hat m(x_i)\big)-\big(t_i-e(x_i)\big)\,\tau(x_i)\Big)^2+\lambda\,\|\tau\|^2
```

That is a weighted least squares problem, so the machine can solve it with the same lines of code.

**Is this customer worth a call?** An offer multiplies the hazard by $\psi$. A call pays when the margin it saves, over the next twelve months, is larger than what the call and the discount cost. For every bill this gives a chance of leaving from which on a call pays:

```math
\text{call, if}\quad \mathbb E[\text{margin}\mid\text{offer}]-\mathbb E[\text{margin}\mid\text{no offer}]>\text{cost}
```

The exact form, with the discount, stands in [`threshold.py`](src/retention_intelligence/threshold.py) and notebook 5.

## Results

| Question | Result | Where |
|---|---|---|
| Who leaves? | In the riskiest tenth 5.3% leave within a month, in the calmest 0.4% | notebook 4a |
| When? | The hazard jumps from 0.7% in month 9 of the contract to 3.3% in month 11, and nearly doubles when the handset gets ten months old | notebook 4b |
| How is the hazard spread? | Half of the customers are below 1.6% a month, one in ten is above 4.1%, and one in a hundred above 10% | notebook 4b |
| What does it look at? | Where the minutes are going, the age of the handset, and how much they talk | notebook 4b |
| Does an e-mail help? | Yes. 15.1% come back instead of 10.6% with the one for women's clothes, 18.3% with the one for men's | notebook 4c |
| Whom does it help? | Writing to the right 53% keeps 85% of the extra visits | notebook 4c |
| Does a retention call help? | Probably a little. The hazard goes to 0.92 of what it was (0.74 to 1.16), and I had assumed 0.80. (0.92 is the middle value. Dollars are computed with the average, 0.93) | notebook 3 |
| Who is worth a $5 call? | With offers as good as I had hoped 1.6% of the customers, and that earns $3,572 a month from 100,000 customers. With offers as good as the measured ones hardly anybody, and it earns $30 | notebook 5 |
| And calling the riskiest tenth? | Loses $24,180 a month | notebook 5 |
| How bad can a bad year get? | $3.1 million of margin walk out in an ordinary one, and $4.3 million in the worst of twenty | notebook 5 |

![The clocks of leaving](reports/figures/45_hazard.png)

## The modelling process

| Step | What was done | Notebook |
|---|---|---|
| Problem, metric and baseline | What both mistakes cost, and what a rule that calls nobody or everybody earns | [1](notebooks/1_frame_the_decision.ipynb) |
| Data cleaning | Ten rules, each with its reason and with what it could bend, in [`cleaning_log.csv`](reports/cleaning_log.csv) | [2a](notebooks/2a_explore_the_data.ipynb) |
| Exploratory data analysis (EDA) | The two clocks, one answer at a time and two together, and the airline | [2a](notebooks/2a_explore_the_data.ipynb) |
| Splitting the data | 60,000 to learn, 20,000 for the level and the cut, 20,000 for the exam | [2b](notebooks/2b_write_the_structure.ipynb) |
| Feature engineering | 64 numbers, 18 yes-or-no answers and 8 words, and what each group adds | [2b](notebooks/2b_write_the_structure.ipynb) |
| Pipeline | One object that prepares a customer and gives the hazard with its range | [2b](notebooks/2b_write_the_structure.ipynb) |
| Model selection | Ten models on the same five folds | [4a](notebooks/4a_search_learn_and_calibrate.ipynb) |
| Hyperparameter tuning | Twelve tries for each of the three best, on three folds | [4a](notebooks/4a_search_learn_and_calibrate.ipynb) |
| Model calibration | Nothing, Platt's line and isotonic stairs, also by group | [4a](notebooks/4a_search_learn_and_calibrate.ipynb) |
| Evaluation on unseen data | The exam, with ranges, and where the model is weakest | [4a](notebooks/4a_search_learn_and_calibrate.ipynb) |
| Explaining the model | Its own matrix, permutation, partial dependence, one customer step by step | [4b](notebooks/4b_why_the_model_thinks_so.ipynb) |
| Causal effect | CATE with six models, Qini curves, the grid with empirical Bayes | [3](notebooks/3_identify_the_effect.ipynb), [4c](notebooks/4c_who_listens.ipynb) |
| Threshold calibration | The border from the costs, against one half, best F2 and the riskiest tenth | [5](notebooks/5_decide_and_watch.ipynb) |
| Deployment and monitoring | Evals, the web service, the plan of an A/B test, alarms, a [memo](reports/memo.md) | [5](notebooks/5_decide_and_watch.ipynb) |

**Tuning brought very little, and that is good news.** The best of twelve random tries improved the machine from a log loss of 0.63471 to 0.63464, and the boosted Cox from 0.62935 to 0.62903. The valley is wide and flat, so the result doesn't hang on one lucky setting.

**Does 60% mean 60%?** With Platt's line the promised and the real shares differ by 1.4 points on average, over fifteen groups on the exam. It was 1.9 before.

![What was promised, and what came](reports/figures/43_calibration.png)

**Where does "leave them alone" become "call them"?** One half is a useless cut here, since hardly anybody leaves with a chance of 50% in a month. The best F2 calls 16% of the customers and loses $45,528 a month, because it has never heard of money. What works is a border with two answers, the risk and the bill:

![Where a call begins to pay](reports/figures/61_border.png)

## Empirical Bayes against lucky cells

I cut the customers of each experiment into a grid, three levels of risk times four levels of promised effect, and measured the effect in every cell. Twelve small cells always contain a lucky one, and a manager who sees "4 points fewer leavers!" wants to roll it out on Monday. **Empirical Bayes** first asks how much the cells differ beyond pure luck, and pulls each one towards the average by as much as it deserves:

```math
\hat\tau_c^{\,\text{EB}}=\bar\tau+\frac{\hat A}{\hat A+s_c^2}\,\big(\hat\tau_c-\bar\tau\big)
```

For the women's e-mail 87% of the differences survive, so they are real. For the retention calls only 26% do, and the wonderful cell shrinks from 4.0 points to 0.3.

![Empirical Bayes doesn't fall for a lucky cell](reports/figures/54_grid_calls.png)

The same idea first came into this project with an airline, where it says how regularly a member flies. There it halves the error of next year's forecast, from 0.041 to 0.022. But look closely: whoever says that all members who fly at all are equally regular does exactly as well. This airline is invented, and its members really do behave like that. Empirical Bayes had noticed it by itself, and so it pulled everybody nearly all the way to the average.

## Value at risk

What a bank asks about its loans, a company can ask about its customers: how much margin walks out of the door in a bad year? I let 100,000 customers live through 10,000 invented years. In a typical one about 20,800 of them leave.

| What is uncertain | Average loss | VaR, one year in twenty is worse | Average of those worst years (CVaR) |
|---|---|---|---|
| Luck alone | $3.14m | $3.18m | $3.19m |
| Luck and the doubt about the model | $3.11m | $3.18m | $3.20m |
| Both, and a weather for everybody | $3.09m | $4.32m | $4.72m |

Whoever counts luck alone gets a lovely thin curve and a false sense of safety. What makes a bad year is whatever hits all customers at once, a new competitor for example. How rough this weather gets can't be learnt from one month, so its spread of 25% is my assumption.

![Luck is harmless, the weather isn't](reports/figures/63_value_at_risk.png)

## The model in production

**Evals, before anybody is called.** [Thirteen limits](reports/evals.csv) have to hold: no forbidden question among the inputs, the ranking, the calibration also for the weakest group, the rule against calling nobody, and the ranking by effect against the ranking by risk. All of them pass. I set the limits after I had seen the first results, so for this model they are a description, and only for the next one a real exam. `python -m retention_intelligence evals` reads them within a second, and GitHub does so after every change.

**An A/B test, which is a plan and hasn't been run.** Among the customers whom the rule would call a lottery picks half. If the offer is as good as hoped, 4.6% leave instead of 5.7%, and one needs 6,138 people in each group. If it is as weak as the measured calls, one needs 52,228. The programme earns money only if $\psi$ is below 0.86, and judging by the Belgian calls the chance of that is 28%. So the honest advice is: a pilot first.

**Alarms.** Do the customers still look like those the model has learnt from (PSI), and do as many leave as were promised? One month of data can't show how the model ages, so this part waits for a real company.

## Ideas from papers, and what they did here

| Idea | From | What happened here | Used |
|---|---|---|---|
| Learn the weights of the questions from the model's own slopes | Radhakrishnan, Beaglehole, Pandit and Belkin (2024) | AUC +0.003 (0.002 to 0.005) against a kernel that treats all questions alike | yes |
| A hazard for months instead of days | Prentice and Gloeckler (1978) | Two clocks. A Cox model with them ranks as well as a logistic regression, and also says when | yes |
| Learn from a file with too many leavers | Prentice and Pyke (1979), King and Zeng (2001) | The chances are right for the world, if the 2% are right | yes |
| Take away what would have happened anyway | Nie and Wager (2021) | Every model in it beats the ranking by risk | yes |
| Choose an uplift model by its Qini curve | Radcliffe (2007), Belbahri and others (2020) | The best one for the men's e-mail | as a rival |
| Pull lucky cells towards the average | Morris (1983) | Keeps 87% of the differences in one experiment and 26% in another | yes |
| Ask what a look is worth before looking | Raiffa and Schlaifer (1961) | A pilot of 4,000 per group is worth $614 a month | for the plan |

## How it is built

| Where | What |
|---|---|
| `sql/` | Checks, cleaning and ratios. DuckDB reads the files where they lie, so there is no database server |
| `cpp/` | The distances and slopes of the machine. Without a compiler the same in NumPy, only slower |
| `src/retention_intelligence/` | `machine`, `hazard`, `uplift`, `qini`, `persuade`, `threshold`, `value`, `calibration`, `features`, `tuning`, `rivals`, `experiment`, `airline`, `monitor`, `evals`, `api` |
| `notebooks/` | Eight, saved with their output, so they can be read without running anything |
| `tests/` | 26 tests on an invented world in which the true hazards and effects are known |

## Run it

Python 3.11 or newer. How to get the data stands in [data/README.md](data/README.md).

```bash
pip install -r requirements.txt && pip install --no-deps -e .
pip install pytest httpx && pytest                    # works without the data

export RETENTION_TELEPHONE=/folder/with/the/files     # they are read there and never copied
python -m retention_intelligence all                  # about two hours on a laptop with 8 cores, most of it for the race and the search
python -m retention_intelligence serve                # http://127.0.0.1:8000/docs
```

Then ask it about somebody. Whatever isn't known may be left out:

```bash
curl -X POST http://127.0.0.1:8000/ask -H 'Content-Type: application/json' \
  -d '{"tenure": 11, "handset_age": 10.9, "bill": 62, "minutes_change": -240}'
```

```json
{
  "leaves next month": 0.0682,
  "nine times in ten between": [0.0172, 0.2536],
  "still there after a year, if nothing changes": 0.429,
  "a contact earns, in dollars": -1.38,
  "ask": false,
  "a contact pays from a chance of": 0.0952
}
```

The answer also carries a record with the version, the fingerprint of the model and the time. There is a `Dockerfile` too, with the commands at its top.

## What the model reveals vs. what is still concealed

The model knows quite well who is restless. Much of what I would love to ask it over a coffee, it can't answer:

- **Whether a call would help the telephone customers.** Nobody wrote down who was asked to stay. The effect comes from other experiments, and whether it travels from Belgium to America and from a clothing shop to a telephone is a hope and not a result.
- **Who listens to a retention call.** In the Belgian data no model finds it, mine included. With 408 leavers in all, there is too little to hear.
- **How often people really leave.** The 2% a month are assumed. If it is 3%, nobody changes places on the list, but every chance and every dollar here moves.
- **Why somebody goes.** Falling minutes come before a goodbye. They may be its cause, or somebody has simply started to use another telephone.
- **How the model ages.** Everybody was seen in one month, about 2001, when a telephone still had buttons :) I would expect the clocks to survive, and the prices not.
- **The airline.** Its publisher says that it is fictitious, so its numbers show how a method works and say nothing about flying.
- **How it would do on fresh customers.** The exam is the same as in the first version of this project, so I had opened it once before, for other models. This machine was built, searched and calibrated without it. Still, a truly fresh exam would be next month's customers.

## Credits

The question of the airline comes from a case of the Consulting & Analytics Club, IIT Guwahati, and the telephone customers from the course GCI World 2026 of the Matsuo-Iwasawa Lab, University of Tokyo.

Data: *Airline Loyalty Program*, Maven Analytics. *MineThatData E-Mail Analytics and Data Mining Challenge*, Kevin Hillstrom (2008). *churn-uplift-mlg*, Théo Verhelst, Denis Mercier, Jeevan Shrestha and Gianluca Bontempi, Machine Learning Group, Université Libre de Bruxelles (2023), CC BY-NC-ND 4.0. No row of any of them is in this repository, and the project isn't connected with their publishers. Typeface: Archivo, SIL Open Font License. Edits assisted by AI.
