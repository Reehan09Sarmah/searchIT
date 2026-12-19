# Dense retrieval: search by meaning (Stage 2)

## The idea in simple words
BM25 asks: *do the same words appear?* Dense retrieval asks: *do the two texts mean similar things?*

A model reads a piece of text and turns it into a list of numbers, called an **embedding** (a vector).
Texts with similar meaning get vectors that point in similar directions. To search, we turn the query into
a vector too, and return the products whose vectors are closest to it.

    "couch"  ->  [0.12, -0.40, 0.33, ...]       384 numbers
    "sofa"   ->  [0.11, -0.38, 0.35, ...]       almost the same list, so close in meaning
    "rug"    ->  [-0.50, 0.21, 0.02, ...]       a different list, so far away

Nobody designs what each number means. The model learned, from a huge amount of text, to place similar things nearby.

### Bi-encoder: queries and products encoded separately
We use a **bi-encoder**: the same model runs twice, *independently*.

    product text --> model --> product vector    (done once, for all 42,994 products, saved to disk)
    query text   --> model --> query vector      (done at search time, one short text)

Because products never need to be looked at together with a query, all product vectors are computed **once, in advance**.
At search time only the query is encoded, then compared with the saved vectors. That is what makes it fast.

(The alternative, a **cross-encoder**, reads the query and one product *together*. It is more accurate but must run
once per product per query, which is far too slow for 43,000 products. It will come later as a *re-ranker* of a short list.)

Our models, both run with `sentence-transformers` and used as they are (no fine-tuning yet):
- `BAAI/bge-small-en-v1.5`: about 33 million parameters, 384 numbers per text. The main model.
- `BAAI/bge-base-en-v1.5`: about 110 million parameters, 768 numbers per text. Same recipe, same maximum length, reported as a second row to see
  whether a bigger model is worth its cost. Storage doubles (768 numbers: about 132 MB) and encoding is several times slower.

## Cosine similarity, by hand
"Close" means the angle between two vectors is small. **Cosine similarity** measures that angle:

    cosine(a, b) = (a . b) / (|a| x |b|)

`a . b` (the dot product) multiplies the numbers pairwise and adds them up. `|a|` is the vector's length.
Result: 1 = same direction, 0 = unrelated, -1 = opposite.

Tiny example with 3-number vectors (real ones have 384; the idea is identical). Query: **oriental vanity** (2, 2, 1).

    query    q  = (2, 2, 1)   length 3.000

    P1  bathroom vanity   (4, 3, 2)   length 5.385
    P2  area rug          (1, 0, 5)   length 5.099
    P3  sofa              (0, 4, 1)   length 4.123

    dot products:   q.P1 = 8+6+2 = 16     q.P2 = 2+0+5 = 7     q.P3 = 0+8+1 = 9

    cosine:   P1 = 16 / (3.000 x 5.385) = 0.990
              P2 =  7 / (3.000 x 5.099) = 0.458
              P3 =  9 / (3.000 x 4.123) = 0.728

    Ranking:  P1 (0.990)  >  P3 (0.728)  >  P2 (0.458)

### Why we normalise: cosine becomes a plain dot product
**Normalising** means dividing a vector by its own length, so every vector has length 1 and only its direction is left.

    q  = (0.667, 0.667, 0.333)
    P1 = (0.743, 0.557, 0.371)    q.P1 = 0.4953 + 0.3715 + 0.1236 = 0.990   (same as the cosine above)
    P2 = (0.196, 0.000, 0.981)    q.P2 = 0.458
    P3 = (0.000, 0.970, 0.243)    q.P3 = 0.728

When both lengths are 1, the bottom of the cosine formula is `1 x 1 = 1`, so **cosine = dot product**.
The dot product is the cheapest operation to run in bulk (one matrix multiplication), so we normalise every vector once, when we save it.

Why not use the raw dot product without normalising? Length would sneak in. If the rug had been stored at ten times the
length, (10, 0, 50), its raw dot product would be 70, beating the vanity's 16, although it points in exactly the same direction as before
(cosine still 0.458). Normalising removes that accident.

## FAISS `IndexFlatIP`: exact search
FAISS is a library for fast vector search. `IndexFlatIP` is its simplest index:
- **Flat**: it just stores all the vectors in one big table, nothing clever.
- **IP**: inner product (the dot product). On normalised vectors this is cosine similarity.

A search multiplies the query vector with every stored vector, then keeps the 500 largest results:

    42,994 products x 384 numbers = 16.5 million multiply-adds per query     (a few milliseconds)
    storage: 42,994 x 384 x 4 bytes = 66 MB                                    (fits in memory with room to spare)

The answer is **exact**: it is the true top 500, not an approximation.

### Why we are not using ANN / HNSW or a vector database
- **ANN (approximate nearest neighbour) such as HNSW** builds a graph so it can skip most vectors. It pays off at millions
  of vectors. At 43,000 there is nothing to speed up: exact search already takes a few milliseconds.
- **It would muddy the experiment.** ANN can miss true neighbours and has its own knobs (graph size, search depth). If dense scores
  came out low we would not know whether the *model* or the *approximation* was to blame. With exact search, any difference from BM25 is the model.
- **A vector database** adds a server, storage and filtering features we do not need. Our vectors are one 66 MB file.

We would revisit this at a catalog of millions of products. Not before.

## Diagram
    OFFLINE (once)                                       ONLINE (each query)
    --------------                                       -------------------
    42,994 product texts                                 "oriental vanity"
          |                                                    |
          v                                                    v
     [ bge-small ]   one vector each                     [ bge-small ]
          |                                                    |
          v                                                    v
     normalise, save  --> data/embeddings/               query vector (normalised)
          |                                                    |
          v                                                    v
     FAISS IndexFlatIP  <------------- dot product with all 42,994 --------+
          |
          v
     top 500 product ids, best first

## Why it might handle "oriental vanity" where BM25 failed, and where it is weak
**The BM25 failure** (see `notebooks/02_bm25_examples.ipynb`): the top 10 were oriental *rugs*. BM25 matched the word
"oriental" in rug names and never combined it with "vanity". Only 164 of 757 relevant products reached the top 500.

**Why dense has a chance:** it compares the meaning of the *whole phrase* to the meaning of the *whole product*. A vanity
that is decorative, carved or Asian-inspired can sit close to the phrase "oriental vanity" without containing the word "oriental".
And a rug that is only about "oriental" is pulled toward rugs, not vanities, because "vanity" is part of the query vector too.
It also bridges vocabulary gaps ("couch" vs "sofa").

**This is a hypothesis, not a promise.** "Oriental" is strongly tied to rugs in the model's training text, so it could repeat the same
mistake. We will look at this query directly in notebook 03.

**Weaknesses:**
- **Brand and model names** ("zakariyah", "kohen"). A rare name is chopped into word pieces with no useful meaning. The embedding blurs it,
  where BM25 finds it exactly. Expect dense to lose here and BM25 to win.
- **Numbers and exact specs** ("5 drawer", "18 inch"). A model reads "5 drawer dresser" and "4 drawer dresser" as nearly the same meaning,
  so it will not reliably separate them. BM25 treats "5" as a word that either matches or not.
- **Exact words that matter**: a query word the shopper insists on can be diluted by meaning-based fuzziness.
- **No fine-tuning**: the model has never seen furniture-store queries and our labels.
- **Opaque**: we cannot say *why* a product scored high, unlike BM25's word counts.
- **Long text is cut off** at 256 tokens, so the end of a long description is never seen.

These strengths and weaknesses are mirror images of BM25's, which is why we will later combine the two (RRF, Stage 3).

## The product text we embed
A product has many fields; the model reads one string. Fixed recipe, in this order:

1. product name
2. product class
3. category path
4. selected feature values: `color`, `material`, `primarymaterial`, `style`, `finish`, `producttype`
   (values only, in that fixed order, duplicates removed)
5. description, cut to about 100 words

Left out on purpose: measurements, country of origin, warranty, assembly, setup time and ratings. They are on almost every product, rarely typed
by shoppers, and would bury the useful words.

### One real product, before and after
Product 2597, **boltongate 5 drawer dresser**.

**Before** (the raw fields):

    product_name        boltongate 5 drawer dresser
    product_class       Dressers & Chests
    category hierarchy  Furniture / Bedroom Furniture / Dressers & Chests
    product_features    76 pieces, 162 words, for example:
                        woodspecies : birch | manufacturedwoodtype : mdf | handlecolor : antique cherry
                        | style : traditional | material : manufactured wood + solid wood | color : cherry
                        | producttype : standard dresser/chest | overallwidth-sidetoside:36
                        | overallproductweight:135.8 | warrantylength:90 days | countryoforigin : viet nam
                        | levelofassembly : partial assembly | mirror : no | adultassemblyrequired : yes ...
    product_description 65 words: "when looking to furnish your traditional home , you choose pieces that are timeless ..."

**After** (the text we embed, 89 words):

    boltongate 5 drawer dresser. Dressers & Chests. Furniture / Bedroom Furniture / Dressers & Chests.
    cherry, manufactured wood + solid wood, traditional, standard dresser/chest. when looking to furnish
    your traditional home , you choose pieces that are timeless . the classic look of the cherry finished
    this collection will allow you to fulfill your design desire . pairing the panel of the collection with
    the traditional look of louis philippe styling instantly creates a classic look to your bedroom .
    carved finials and squared pilasters provide traditional style .

Of the 76 feature pieces only four values survive: cherry, manufactured wood + solid wood, traditional, standard dresser/chest.
The description was under 100 words, so nothing was cut.

Across the catalog (estimated with this recipe): the text is **85 words on average** (median 90, 95% below 133). 22% of products
have a description longer than 100 words (those get cut), and 14% have none. The model counts word *pieces* (tokens), which are
usually more than words, so we expect roughly 1.3 to 1.5 times as many tokens as words. **The maximum length is fixed at 256 tokens**
(about 95% of the texts fit); anything longer is cut at the end. When we build, we check the real share that fits with the model's own tokenizer and report it.

## Knobs we will tune and what each one changes
| Knob | What it changes | Start | Cost to test |
|---|---|---|---|
| **Query prefix** on/off | The BGE authors suggest putting a short instruction ("Represent this sentence for searching relevant passages: ") in front of *queries* (not products) when a short query searches longer text. It nudges the query vector toward "looking for a passage". The model card says it works acceptably without it; we will test it ourselves. | try both | cheap: only the 480 queries are re-encoded |
| **Description length** (words kept) | More description = more detail and more words the query can match, but the useful name/category signal is diluted and encoding is slower. Zero = no description. | 100 | slow: every product is re-encoded. We only test 0, 50, 100 and 200 *after* reporting how long one full encoding takes. |

**No longer a knob: maximum sequence length.** It is fixed at **256 tokens**, because about 95% of the texts fit and a longer limit mainly slows encoding.
Everything else is also fixed for this phase: the models, normalised vectors, exact search, top 500, the product text recipe.

**Choosing without cheating:** as with BM25, any knob value is picked using the training queries of each fold only, and reported on the held-out test queries.
(The model itself is not trained on our labels, but choosing a knob by looking at labels is still a mild form of learning.)

## How we will measure it
Same setup as BM25, so numbers are directly comparable:
- **5 folds, split by query**, the same folds as before (seed 0).
- **Metrics:** capped Recall@500, plain Recall@500 and NDCG@10, as mean ± std over the 5 folds. Relevant = Exact or Partial.
- **Paired comparison against BM25** (with the `configs/bm25.yaml` settings: `k1 = 1.8`, `b = 0.45`, variant (b)): per-query difference, % of queries improved / worse / same, and a paired bootstrap 95% interval of the mean difference.
- **Overlap.** Take each query's relevant products (Exact or Partial) and ask who found them in their own top 500:

      found by dense only  |  found by both  |  found by BM25 only  |  found by neither

  Counted over all relevant products and averaged per query. This tells us whether dense *adds* products BM25 cannot reach (a reason to combine them) or mostly finds the same ones.
- **Notebook `03_dense_examples.ipynb`:** the same 5 queries as notebook 02 (bathroom lighting, ergonomic chair, wayfair coffee table, oriental vanity, stainless steel free standing shower caddy), BM25 and dense side by side, with the relevant products each one missed.
- **Two models:** the same table for `bge-small` (384 numbers) and `bge-base` (768 numbers), as two rows, with the encoding time of each.
  If encoding `bge-base` on the laptop is too slow, a Colab notebook encodes the products on a GPU and saves the vectors file, which is copied into `data/embeddings/`.
- **Housekeeping:** product vectors are saved to `data/embeddings/` (gitignored), and the encoding time (and the device it ran on) for both models is recorded in `docs/results.md`.
  Downloads stay inside the project: the `uv` cache in `.cache/uv` and the Hugging Face model cache in `.cache/huggingface` (both gitignored), and torch is the CPU build.
