import nltk
from nltk.corpus import treebank
from nltk.tag import hmm

nltk.download("treebank")
nltk.download('universal_tagset')

train_data = treebank.tagged_sents(tagset='universal')[:3000]
test_data=treebank.tagged_sents(tagset='universal')[3000:3100]

hmm_tagger = trainer.train(train_data)

sample_sentence = "The quick brown fox jumps over the lazy dog".split()
tagged_sentence = hmm_tagger.tag(sample_sentence)
print("POS Tagged SEntence:")
for word,tag in tagged_sentence:
    print(f"{word}->{tag}")