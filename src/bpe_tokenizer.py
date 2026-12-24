import tokenizers
from collections import defaultdict
from tokenizers.pre_tokenizers import ByteLevel

def compute_pairs(word_freq, splits):
    #store freq of adjacent token pairs in a defaultdict
    pairs = defaultdict(int)
    for word, freq in word_freq.items():
        split = splits[word]
        for i in range(len(split) - 1):
            pair = (split[i], split[i + 1])
            #weigh pair freq word appears in
            pairs[pair] += freq
    return pairs

def merge_pair(a, b, splits, word_freq):
    #merge the most frequent pair of tokens into a new token and update the splits accordingly
    for word in word_freq:
        split = splits[word]
        if len(split) == 1:
            continue

        i = 0
        #replace adjacent tokens with merge pair tokens in the splits for each word
        while i < len(split) - 1:
            if split[i] == a and split[i + 1] == b:
                split = split[:i] + [a + b] + split[i + 2 :]
            else:
                i += 1
        splits[word] = split
    return splits

def build_tokenizer(vocabulary, merges):
    #to each token give it an id
    token_to_id = {token: i for i, token in enumerate(vocabulary)}
    tokenizer = tokenizers.Tokenizer(
        tokenizers.models.BPE(vocab=token_to_id, merges=merges)
    )
    #btye level preproc as when training
    tokenizer.pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    tokenizer.decoder = tokenizers.decoders.ByteLevel()
    return tokenizer

def train_python(texts, vocab_size=200):
    pre_tokenizer = ByteLevel(add_prefix_space=False, use_regex=True)
    word_freq = defaultdict(int)
    #count the frequency of each word in the training texts post pre-tokenization
    for text in texts:
        for word, _ in pre_tokenizer.pre_tokenize_str(text):
            word_freq[word] += 1
    #init alphabet with all unique characters in the training texts
    alphabet = sorted({char for word in word_freq for char in word})
    if not alphabet:
        raise ValueError('Training text must be nonempty.')
    
    if vocab_size < len(alphabet):
        raise ValueError('Vocabulary size is smaller than the observed alphabet.')
    #init splits with each word split into its chars
    splits = {word: list(word) for word in word_freq}
    vocabulary = alphabet.copy()
    merges = []

    while len(vocabulary) < vocab_size:
        pairs = compute_pairs(word_freq, splits)
        if not pairs:
            break

        best_pair = max(pairs, key=pairs.get)
        # Preserve the learning implementation's last-tied-pair policy.
        for pair, freq in pairs.items():
            if freq == pairs[best_pair]:
                best_pair = pair

        a, b = best_pair
        splits = merge_pair(a, b, splits, word_freq)    
        merges.append(best_pair)
        vocabulary.append(a + b)
    tokenizer = build_tokenizer(vocabulary, merges)
    return tokenizer, vocabulary, merges

def encoder(text, tokenizer):
    """Reject unseen bytes rather than silently dropping input characters."""
    vocabulary = tokenizer.get_vocab()
    for word, _ in tokenizer.pre_tokenizer.pre_tokenize_str(text):
        if any(char not in vocabulary for char in word):
            raise ValueError('Input contains bytes missing from the training alphabet.')
    return tokenizer.encode(text).ids


def decoder(token_ids, tokenizer):
    return tokenizer.decode(token_ids, skip_special_tokens=False)
