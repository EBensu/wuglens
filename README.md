# WugLens

A small Turkish language model, built from scratch, and a set of experiments that ask what it learned: the rule of vowel harmony, or only the words it read.

**[Try it in the browser](https://ebensu.github.io/wuglens/)** · [Türkçe README](README.tr.md)

![Typing an invented word, then pushing one direction inside the model until its suffixes flip](docs/demo.gif)

In 1958 Jean Berko showed children a creature called a *wug* and asked for two of them. A child who says *wugs* knows the rule, because nobody can have memorised that word. WugLens asks a language model the same kind of question in Turkish, then looks inside for the answer.

In Turkish, a suffix changes its vowels to match the last vowel of the word: *ev-ler* (houses) but *okul-lar* (schools). The model is a character-level transformer with 1,815,744 parameters. It read about 24 million characters of Turkish sentences and was never told this rule. It is asked to add seven suffixes to 400 invented words, such as *bekom*, that do not occur in its training text, not even as the start of a longer word.

## What came out

All transformer numbers are averages of three training runs.

- **It applies the rule.** The model picks the correct suffix 92.1% of the time (single runs: 90.7–93.3; guessing gives 28.6%). That alone proves little: a 7-gram model, which only counts letter sequences, reaches 91.8%, because the last vowel usually sits right next to the suffix.
- **It finds out by itself where to look.** With two consonants between the vowel and the suffix, the 7-gram falls to 42.3% and the transformer stays at 96.9%. The task is not hard once you know where to look: a counting model that is handed the last vowel gets 100.0% there. Nobody handed it to the transformer.
- **It relies on the right letter.** Hide the last vowel from it and accuracy falls to 31.6%. Hide the first vowel instead and it stays at 89.8%.
- **The rule can be turned from the inside.** One direction in the hidden state separates front-vowel words from back-vowel words. Pushing along it moves 98.2% of the suffixes to the other side, with the word itself unchanged. A random push of the same size gives 6.2%, close to the 4.8% the model gets wrong by itself.
- **Two directions reach every vowel.** Lip rounding has a direction of its own, nearly at right angles to the first (cosine 0.16). With both, the model can be sent to *ı, i, u* or *ü* on demand: 77.1% success on words that would not take that vowel by themselves, against 7.1% for random pushes.
- **Size buys memory, not the rule.** The small model (112,064 parameters) reaches 93.6% on invented words, but gets 2.3 of 15 irregular plurals right against 13.7 for the large one.
- **Its own inventions follow the rule too, up to a point.** Left to make up words, the model keeps all vowels front or all back in 57.8% of 1761 new words. Real words do so 73.6% of the time, the same inventions with shuffled vowels 28.5%.
- **A second rule is only half learned.** See consonant softening below.

| Model | Bits per character | Invented words | 1 consonant | 2 | 3 | 4 | Irregular words |
|---|---|---|---|---|---|---|---|
| Large transformer | 1.60 | 92.1% | 99.3% | 96.9% | 89.5% | 73.0% | 13.7 / 15 |
| Small transformer | 2.11 | 93.6% | 99.2% | 99.0% | 89.9% | 60.7% | 2.3 / 15 |
| 3-gram | 2.89 | 61.7% | 38.3% | 38.0% | 37.5% | 37.5% | 1.0 / 15 |
| 5-gram | 1.89 | 90.7% | 97.0% | 43.8% | 38.3% | 37.5% | 10.0 / 15 |
| 7-gram | 1.66 | 91.8% | 97.3% | 42.3% | 38.3% | 37.5% | 13.0 / 15 |
| 9-gram | 1.70 | 91.8% | 97.3% | 42.3% | 38.3% | 37.5% | 13.0 / 15 |
| Vowel-tier counts | 2.79 | 94.5% | 100.0% | 100.0% | 100.0% | 100.0% | 4.0 / 15 |

*Vowel-tier counts* is a counting model that sees the last vowel of the word, however far back, plus two characters. It is a poor model of text in general, as its bits per character show.

*Bits per character*: how well unseen sentences are predicted; lower is better. *1 to 4 consonants*: accuracy when that many consonants separate the last vowel from the suffix (guessing gives 37.5%). *Irregular words*: loanwords such as *saat*, plural *saatler*, where the rule gives the wrong answer and the form has to be remembered.

### Turning the rule

The direction is the difference between the average hidden states of front-vowel and back-vowel words, taken from half of the invented words and tested on the other half. *Crossed* means every suffix vowel moved to the other side. *Exact* also asks that nothing else changed.

| Suffix | Crossed | Exact |
|---|---|---|
| plural | 100.0% | 100.0% |
| locative | 98.3% | 90.7% |
| ablative | 98.2% | 92.7% |
| accusative | 95.8% | 57.0% |
| genitive | 95.3% | 58.3% |
| our | 99.8% | 58.7% |
| with | 100.0% | 63.7% |

This first push carries frontness and little else. Suffixes with four forms also need the right lip rounding (*ı/u*, *i/ü*), so there the exact form is often missed. A second direction, for rounding, is found in the same way. Strength and layer are chosen on the first half of the words.

| Target vowel | Reached, both directions | Reached, random pushes |
|---|---|---|
| ı | 78.9% | 5.8% |
| i | 82.6% | 15.4% |
| u | 70.9% | 2.2% |
| ü | 76.1% | 5.2% |

### Consonant softening

A final *k, p, ç* turns into *ğ, b, c* before a vowel: *kitap, kitabı*. In longer words this is regular; in one-syllable words it often does not happen (*kök, kökü*).

| Model | Softens before a vowel, two syllables | Same, words in *k* | One syllable in *k* | Keeps the hard letter before a consonant |
|---|---|---|---|---|
| Large transformer | 76.2% | 77.8% | 23.5% | 92.0% |
| Small transformer | 77.7% | 83.6% | 26.5% | 89.9% |
| 7-gram | 75.8% | 79.2% | 75.0% | 98.1% |

The transformer softens long words often but not reliably, so this is not a mastered rule. It does treat short words in *k* differently, which the counting model does not. Only 22 one-syllable stems in *k* are unused in the training text, so that column is less certain (95% interval for the large model: 15.9–31.1%).

## How the test works

1. **Invent words.** Two syllables, Turkish-looking, balanced over the eight vowels. In half of them the two vowels clash in frontness, so only the last one gives the right answer.
2. **Offer every form.** For *bekom* and the locative: *bekomda, bekomde, bekomta, bekomte*. The model scores each one followed by a space, after five different openings.
3. **Count a hit** only if the form required by the rule gets the highest probability. Intervals come from resampling words, not individual questions.
4. **Remove letters.** Attention plots can mislead, so the claim about the last vowel is tested by cutting every attention edge that leads to it, in all layers.
5. **Push.** Add the front/back direction to the hidden state after one layer, chosen on the first half of the words.

## Run it

```bash
pip install -r requirements.txt
export PYTHONPATH=.
python scripts/prepare_data.py                 # 28 MB, checked against SHA-256
for s in 0 1 2; do
  python scripts/train.py --name tiny-$s --seed $s --dim 64 --layers 2 --heads 4 --steps 5000
  python scripts/train.py --name base-$s --seed $s   # 60 to 90 minutes on two CPU cores
done
python scripts/evaluate.py                     # writes results/
python scripts/invent.py                       # words made up by the model, and the filter for the page
python scripts/export_web.py                   # int8 weights for docs/
python -m pytest
```

No GPU is needed. The published models were trained with `--bf16`, which is faster on CPUs that support it (large models only). Other hardware or library versions can shift the numbers slightly. The page uses the run with seed 0.

## What is where

| Path | Content |
|---|---|
| `wuglens/model.py` | The transformer, with hooks for cutting attention and pushing hidden states |
| `wuglens/ngram.py` | Counting baselines: Witten–Bell n-gram and vowel tier |
| `wuglens/bloom.py` | Filter that tells the page which words are not new |
| `wuglens/harmony.py` | The rule, used only as the answer key |
| `wuglens/nonce.py` | Generator for invented words |
| `scripts/` | Data, training, evaluation, export |
| `docs/` | The page. `engine.js` runs the model in plain JavaScript |
| `results/` | Every measurement quoted above |

## Limits

- Three runs per size show the spread, but they are still few. With four consonants the runs disagree widely (large 61.5–90.7%, small 37.9–80.1%), so that column says nothing firm about model size.
- Vowel loss (*burun, burnu*) and softening of *t* are not tested. Endings of three and four consonants are not natural Turkish. They are a stress test.
- Sentences were split at random, so sentences from one article can fall on both sides of the split. This may flatter bits per character. It does not touch the invented words.
- No human answers were collected for these invented words.
- The model makes plausible words, not meaningful sentences. At this size, free text comes out as nonsense, so the page does not offer it. An invented word can still be a real word that the training text happens to lack.

## Related work

None of the ingredients is new, and the project does not claim so.

- Rodd (1997) trained a character-level recurrent network on Turkish words and looked for vowel harmony in its hidden units.
- Silfverberg et al. (2021) found a few dimensions of a recurrent network that encode Finnish consonant gradation, and could control the process by scaling them. The sliders on the page are close relatives of that experiment.
- Astrach and Pinter probe transformers trained on inflection and find Turkish vowel harmony in the encoder rather than in the letter embeddings.
- Weissweiler et al. (2023) and Ismayilzada et al. (2025) give invented Turkish words to large language models.

What is offered here is a small, public and repeatable version: a language model whose training text is fully known, counting baselines of two strengths, controls for every intervention, and a page where anyone can try their own word.

## Data and licence

Source available for viewing only. Not open source. See [LICENSE](LICENSE). The same terms apply to the model weights.

Third-party material keeps its own terms. Training text: Turkish sentences from [Common Voice](https://github.com/common-voice/common-voice), CC0, downloaded at a pinned commit and not stored here. Typeface: Gabarito, SIL OFL 1.1. Details in [DATA_LICENSE](DATA_LICENSE).

## References

- Astrach, G., and Pinter, Y. Probing subphonemes in morphology models. arXiv:2505.11297.
- Berko, J. (1958). The child's learning of English morphology. *Word*, 14.
- Becker, M., Ketrez, N., and Nevins, A. (2011). The surfeit of the stimulus: Analytic biases filter lexical statistics in Turkish laryngeal alternations. *Language*, 87(1).
- Ismayilzada, M. et al. (2025). Evaluating morphological compositional generalization in large language models. *NAACL 2025*.
- Rodd, J. (1997). Recurrent neural-network learning of phonological regularities in Turkish. *CoNLL97*.
- Silfverberg, M., Tyers, F., Nicolai, G., and Hulden, M. (2021). Do RNN states encode abstract phonological processes? *NAACL 2021*.
- Vaswani, A. et al. (2017). Attention is all you need.
- Weissweiler, L. et al. (2023). Counting the bugs in ChatGPT's wugs. arXiv:2310.15113.
- Witten, I. H., and Bell, T. C. (1991). The zero-frequency problem. *IEEE Transactions on Information Theory*, 37(4).
