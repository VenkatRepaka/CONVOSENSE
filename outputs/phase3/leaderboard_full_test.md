| Participant | Run | Approach | Public (50) | Private (51) | Full test (101) |
| --- | --- | --- | ---: | ---: | ---: |
| *Team 9 (host)* | *llm-claude* | *Phase 3 LLM baseline: Claude Opus 5.5 zero-shot with our guideline prompt, through the API* | *0.541* | *0.530* | *0.541* |
| Khurram Shafique | run4 | Mean of the class probabilities of run1, run2 and run3 | 0.391 | 0.508 |  |
| William Elder | run1 | TF-IDF + logistic regression, with context | 0.351 | 0.488 |  |
| Khurram Shafique | run2 | MPNet embeddings (last message + conversation), MLP | 0.404 | 0.484 |  |
| *Team 9 (host)* | *final-model* | *Our final model: Twitter-RoBERTa sentiment model fine-tuned on train + validation (the model in the app)* | *0.443* | *0.472* | *0.461* |
| *Team 9 (host)* | *tfidf-lr* | *Baseline: TF-IDF + logistic regression (on Kaggle as Group 9_logistic_regression)* | *0.398* | *0.463* | *0.428* |
| Elijah Zinsli | run3 | RoBERTa-large fine-tuned, with context, refit on train + validation | 0.462 | 0.456 |  |
| Khurram Shafique | run3 | Twitter-RoBERTa sentiment model, fine-tuned end to end | 0.475 | 0.454 |  |
| Aseel Salameh | run2 | Frozen Twitter-RoBERTa features + small neural network | 0.299 | 0.454 |  |
| Ian Slackta | run2 | MPNet embeddings (last message + conversation), MLP | 0.409 | 0.454 |  |
| *Team 9 (host)* | *llm-gpt5* | *Phase 2a LLM baseline: GPT-5 zero-shot, pasted into ChatGPT, 50 of the 101 test conversations* |  |  | *0.447 (on 50)* |
| Jaqueline Marroquin | run1 | BERT features + balanced logistic regression | 0.273 | 0.428 |  |
| Daud Jan | run1 | TF-IDF (words and word pairs) + logistic regression on the full conversation | 0.318 | 0.411 |  |
| Aseel Salameh | run3 | Frozen Twitter-RoBERTa features + logistic regression | 0.436 | 0.411 |  |
| Cross Pui | run3 | MiniLM embeddings + MLP, last message only | 0.366 | 0.408 |  |
| Elijah Zinsli | run2 | BERT-base fine-tuned, with context, 6 epochs | 0.329 | 0.396 |  |
| Aseel Salameh | run1 | TF-IDF word and character counts + logistic regression | 0.312 | 0.384 |  |
| Rafat Saeed | run5 | Character TF-IDF + balanced logistic regression, with conversation context | 0.395 | 0.365 |  |
| Ian Slackta | run1 | Character TF-IDF on last message and conversation, logistic regression | 0.375 | 0.342 |  |
| Khurram Shafique | run1 | TF-IDF word + character n-grams with conversation context, logistic regression | 0.288 | 0.331 |  |
| Elijah Zinsli | run1 | BERT-base fine-tuned, with context, 4 epochs | 0.388 | 0.323 |  |
| Luke Stemmerich | run1 | TF-IDF + regularized logistic regression | 0.272 | 0.296 |  |
| Bradley Moore | CST-T | BERT features + neural network (128, 32) | 0.223 | 0.185 |  |
| Bradley Moore | CST-T2 | BERT features + neural network (256, 64) | 0.248 | 0.181 |  |
| Bradley Moore | CST-T3 | BERT features + neural network (384, 96) | 0.214 | 0.173 |  |
| *Team 9 (host)* | *random* | *Baseline: uniform random guess, seed 3 (on Kaggle as Group 9_dummy_baseline)* | *0.266* | *0.148* | *0.208* |
| *Team 9 (host)* | *majority* | *Baseline: always predicts Frustrated or complaining* | *0.118* | *0.121* | *0.119* |
