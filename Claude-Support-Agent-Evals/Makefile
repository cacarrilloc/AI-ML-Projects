test:
	pytest -q
	supportevals selftest

smoke:
	supportevals run --limit 5 --reps 1 --out results/smoke

eval:
	supportevals run --reps 2

calibrate:
	supportevals calibrate-judge

.PHONY: test smoke eval calibrate
