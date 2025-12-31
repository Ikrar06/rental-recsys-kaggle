# Rental Product Recommendation System

Session-based recommendation system for children's product rental service using collaborative filtering and sequential pattern mining.

## Performance

- **Baseline Score**: 0.31376
- **Best Model Score**: 0.32321 (+3% improvement)
- **Metric**: Recall@6

## Project Structure

```
kaggle-recsystem/
├── notebooks/
│   ├── baseline/              # Validation framework
│   ├── experiments/           # Model iterations
│   └── validated/             # Best model (LB 0.32321)
├── README.md
├── requirements.txt
└── .gitignore
```

## Model Architecture

### Components

1. **PopularityModel** - Category and brand-aware baseline
2. **AdvancedSequentialModel** - Position-weighted multi-hop transitions
3. **EnhancedCooccurrenceModel** - Intent-boosted co-occurrence patterns
4. **ItemEmbeddingModel** - Sparse matrix similarity
5. **SearchQueryMatcher** - Query-product matching
6. **AdvancedEnsemble** - Adaptive weighted ensemble

### Key Techniques

- Position-aware weighting with decay
- Multi-hop transitions (3-step lookahead)
- Intent signal boosting (Cart: 1.5x, Checkout: 2.0x)
- Temporal relevance decay
- Old/new site co-purchase integration
- Context-aware ensemble weighting

## Validation Strategy

**Split**: 85% training, 15% validation
**Ground Truth**: Hide last 50% of product views
**Calibrated Multiplier**: 2.694x

### Performance Estimation

```
Estimated LB = CV Score × 2.694
```

| CV Score | Estimated LB | Decision |
|----------|--------------|----------|
| < 0.10   | < 0.27       | Don't submit |
| 0.10-0.11 | 0.27-0.30   | Borderline |
| 0.12     | 0.32         | Baseline |
| 0.13-0.14 | 0.35-0.38   | Good |
| > 0.15   | > 0.40       | Excellent |

## Hyperparameters (Best Model)

```python
COPURCHASE_WEIGHT = 3.0
COOCCURRENCE_WEIGHT = 1.0
OLD_SITE_DISCOUNT = 0.3

POSITION_DECAY = 0.85
LAST_ITEM_BOOST = 3.0
FIRST_ITEM_WEIGHT = 0.5

CART_BOOST = 1.5
CHECKOUT_BOOST = 2.0

TRANSITION_WEIGHT = 1.5
COOCCUR_WEIGHT = 1.2
EMBEDDING_WEIGHT = 1.0
CATEGORY_WEIGHT = 0.8
SEARCH_WEIGHT = 0.7
POPULARITY_WEIGHT = 0.5
```

## Usage

### Validation Mode

```python
ENABLE_VALIDATION = True
SUBMIT_MODE = False
```

Run to get CV score and estimate LB performance.

### Submission Mode

```python
ENABLE_VALIDATION = False
SUBMIT_MODE = True
```

Generate submission.csv for Kaggle.

## Experimental Results

| Model | LB Score | Notes |
|-------|----------|-------|
| Baseline | 0.31376 | Popularity + Cooccurrence |
| Advanced | 0.28542 | Over-concentrated (failed) |
| Ultra Advanced | 0.28542 | Too complex (failed) |
| Validated | 0.32321 | Best performance |

## Key Insights

1. Coverage does not equal performance (61.5% coverage optimal)
2. Aggressive boosting (>3.0) causes over-concentration
3. Intent signals significantly improve relevance
4. Multi-hop transitions capture longer patterns
5. Validation CV is ~2.7x harder than test set

## Requirements

```
pandas>=1.3.0
numpy>=1.21.0
scipy>=1.7.0
scikit-learn>=0.24.0
tqdm>=4.62.0
```

## Data Files

Expected input (not included):
- `metrika_visits.csv`
- `metrika_hits.csv`
- `new_site_products.csv`
- `new_site_orders.csv`
- `old_site_products.csv`
- `old_site_orders.csv`

Download from Kaggle competition page.

## License

MIT
