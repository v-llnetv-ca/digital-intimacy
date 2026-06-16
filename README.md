# Digital Intimacy
### On dating apps, brand pivots, and who gets to define intimacy

## Overview

This project analyses 117,000 Google Play Store reviews across Tinder, Bumble and Hinge to investigate whether recent brand pivots exist in user consciousness or only in marketing materials.

All three apps have made the same strategic move: away from casual dating, toward meaningful connection and long-term relationships. This analysis asks who users are actually believing — and what the machines will repeat.

## Research Question

Do the brand pivots of Tinder, Bumble and Hinge exist in how users talk about these apps, or only in their marketing materials?

## Methodology

**Data:** Google Play Store reviews scraped from Kaggle, filtered to January 2023 onwards to capture the full post-pivot period. 117,000 substantive reviews (content length > 100 characters) across three apps.

**Sentiment Analysis:** VADER (Valence Aware Dictionary and sEntiment Reasoner), a rule-based sentiment model that assigns each review a compound score from -1 (most negative) to +1 (most positive). Chosen for its strong performance on short, informal text.

**Topic Modelling:** BERTopic, using sentence transformers to embed reviews into a vector space and cluster them into themes automatically via HDBSCAN. Run separately per app so topics reflect each app's own discourse. Minimum cluster size of 50, bigrams enabled to capture multi-word phrases.

**Cross-Analysis:** Sentiment by theme per app, surfacing not just what users mention but how they feel about it.

## Key Findings

**Finding 1 — Brand Penetration**
Hinge is the only app where brand positioning has penetrated user consciousness. "Designed to Be Deleted" emerges as a distinct user-generated topic cluster (514 reviews) with positive sentiment. Tinder and Bumble have no equivalent.

**Finding 2 — Bumble's Silence**
Women's Experience accounts for just 5.7% of Bumble's post-rebrand discourse, with neutral sentiment (-0.009). The founding proposition that differentiated Bumble has almost disappeared from user language.

**Finding 3 — Hinge Wins the Comparison**
Tinder generates no competitor comparison discourse. When Bumble and Hinge users benchmark apps against each other, Hinge wins. Competitor comparison sentiment for Hinge is +0.25 with a mean star rating of 2.3 against a dataset median of 1.0.

**Finding 4 — The Intimacy Gap**
All three apps pivot toward meaningful connection. None of them feel like it. The public record is dominated by account bans, monetisation complaints and fake profiles. Tinder generates no Success Stories topic cluster at all.

## Tools

- Python
- Pandas
- VADER (vaderSentiment)
- BERTopic
- Matplotlib
- Google Play Store review datasets via Kaggle