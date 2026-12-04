| POST /listings | Submit a flat; the Price Gate sets it live, rejected or pending review |
| GET /listings | Live listings with filters (locality, zone, bhk, max_price_cr) |
| GET /listings/{id} | Public view if live; owner view with X-Edit-Token |
| PUT /listings/{id}/price | Resubmit a price (needs X-Edit-Token); the gate runs again |
