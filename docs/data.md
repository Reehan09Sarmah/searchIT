# WANDS data: key facts

Source: `data/raw/` (see `notebooks/01_explore.ipynb` for how each number was found).

## Format
- Files are **tab-separated** despite the `.csv` extension: read with `sep="\t"`.
- Some text contains a broken character (e.g. `D�cor`), already present in the files.

## Size
- 42,994 products, 480 queries, 233,448 labels.
- Takeaway: small enough to hold in memory and score every product for every query.

## Labels
| Label | Count | % |
|---|---|---|
| Partial | 146,633 | 62.8 |
| Irrelevant | 61,201 | 26.2 |
| Exact | 25,614 | 11.0 |

- Takeaway: Exact matches are rare; separating Exact from Partial is the hard part.

## Labels per query
- Mean 486, median 216, min 1, max 4,329 (15 queries have under 50).
- A typical query has labels for about 0.5% of the catalog (mean 1.1%).
- Takeaway: ~99% of products are unlabeled for any query. Unlabeled means unknown, not irrelevant.
- 1,575 repeated (query, product) pairs; only 14 have conflicting labels.

## Queries
- Mean 3.4 words; most common length is 3 (169 queries), then 2 (109); 23 are one word, longest is 10.
- 188 distinct `query_class` values; top: Wall Art 20, Accent Chairs 16, Beds 15, Area Rugs 15, Coffee & Cocktail Tables 10.
- 6 queries have no class.
- Takeaway: short queries; the class is spread thin across many product types.

## Product features (`attr : value|attr:value`)
- Parsed: ~2.38M pairs, 7,948 distinct attribute names, ~55 per product.
- Separator style is inconsistent (`name : value` vs `name:value`): trim whitespace.
- Most common attributes are admin/measurements (weight 93%, country of origin 79%, warranty, width/height/depth).
- Useful ones are rarer: `producttype` 54%, `dsprimaryproductstyle` 42%, `style` 39%, `color` 35%, `material` 19%.
- Attributes whose values appear in queries: color family (`color` 72 queries, `basecolor`, `framecolor`...), product type (`producttype`, `itemsincluded`), `finish`, `roomuse`, `installationlocation`.
- Takeaway: color, product type, finish and room are worth using; most attributes are noise.

## Missing values
- Products: ratings/reviews 22%, `product_description` 14%, `product_class` 6.6%, `category hierarchy` 3.6%.
- `product_name` and `product_features` always present.
- Queries: `query_class` missing for 6 (1.2%). Labels: none missing.
- Takeaway: product name is the safe text field; descriptions and ratings need a fallback.

## Ratings
- `rating_count`: median 42, mean 430, max 109,226 (very skewed); about 9,300 rated products have under 10 ratings.
- `average_rating`: median 4.5, mean 4.53, 75% of rated products at 4.5 or above.
- Takeaway: stars barely separate products; rating_count (popularity) is the more useful signal, when present.
