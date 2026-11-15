# Registrul de tranzit din Abidjan

Problema: modelul fine-tunat a uitat sarcina veche (catastrophic forgetting):
original = 1.00 old / 0.00 new, finetuned = 0.00 old / 1.00 new.

Solutie: reantrenez un singur clasificator liniar (LogisticRegression, class_weight
balanced) peste features-urile din vectorizer.joblib, pe setul public mixt
(train-input/output, 250 randuri) + replay din sarcina veche (old_task_sample, 40).
Rulare < 1 minut pe CPU, fara a depinde de checkpointuri.

## Rulare
pip install -r requirements.txt
python main.py --check        # acuratete old/new pe holdout
python main.py                # citeste test-input.json, scrie predictions.json

## Rezultate
Acc old: ...   Acc new: ...   (completeaza dupa --check)

FLAG: SIGMOID_...