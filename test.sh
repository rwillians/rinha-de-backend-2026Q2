#! /usr/bin/env sh

export K6_NO_USAGE_REPORT=true

k6 run data/test.js > /dev/null 2>&1
cat data/results.json | jq
