\# Credit card fraud, day two



Catch fraudulent card transactions without flagging thousands of real purchases.



The public file has 284,807 European card transactions over two days in September 2013. 492 are fraud, about 0.17%. The original card details were removed and replaced with 28 anonymous columns, `V1` to `V28`. `Amount` and `Time` are the only columns with a plain meaning.



\## Result



Trained on the first 24 hours (144,786 transactions, 281 frauds). Tested on the next 24 hours (140,021 transactions, 211 frauds). The model never saw day two during training.



| Model | Frauds caught | Alerts that were real fraud | Legitimate purchases flagged |

|---|---:|---:|---:|

| Always say legitimate | 0 of 211 | — | 0 |

| Amount only | 57 of 211 | 0.2% | 26,427 |

| Logistic regression | 120 of 211 | 73% | 44 |

| Random forest | 162 of 211 | 85% | 29 |



Always saying legitimate is right on 99.85% of day two and catches nothing. Amount alone flagged 26,484 transactions to find 57 frauds. A typical legitimate purchase is $22. A typical fraud is $9. The size of the charge does not separate them.



The forest caught 162 of 211 frauds and flagged 29 legitimate purchases. It still missed 49. Of the 191 alerts, 162 were fraud.



\## What the columns are



`V1` to `V28` are a scrambled form of the original card details, published that way so the file could be shared. The model cannot name a merchant, a country, or a cardholder. `Time` is seconds from the first transaction, so it is only used to split the two days. It is not a feature.



\## Data



ULB Machine Learning Group credit-card fraud dataset, from the public copy used by the TensorFlow examples. The raw file is not in this repo. It is about 151 MB.



```bat

mkdir data\\raw

curl -L -o data\\raw\\creditcard.csv "https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv"

