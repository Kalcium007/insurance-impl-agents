# Aegis Motor Comprehensive — Implementation Notes

Product code: `AEGIS-MOTOR-COMP`
Version: 2024.2
Status: active

## Covers

Own damage, third-party property, third-party injury, and personal accident
for the named driver. Engine protect, zero depreciation, and roadside
assistance are optional riders.

## Waiting periods

Own-damage and third-party claims have no waiting period after policy
inception, except for total-loss claims arising from flood, which require
the policy to have been in force for 48 hours.

Engine-protect rider claims require a 72-hour waiting period from rider
inception.

## Exclusions

Wear and tear, mechanical breakdown without accidental damage, drunk driving
(BAC above the statutory limit), and unlicensed driving are not covered.

## Claims

Cashless claims are settled only at network garages listed in
`products.sqlite` table `network_garages`. Reimbursement claims require an
FIR for any loss above INR 50,000.

## Premium

Base own-damage premium is stored in `products` for each IDV band.
No-claim bonus: 0% year 1, 20% year 2, 25% year 3, 35% year 4, 45% year 5+.
