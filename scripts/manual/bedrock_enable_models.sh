#!/usr/bin/env bash
# Enable Bedrock models via CLI (FTU + marketplace agreement).
# Usage:
#   ./scripts/manual/bedrock_enable_models.sh
#   ./scripts/manual/bedrock_enable_models.sh anthropic.claude-haiku-5-5 amazon.titan-embed-text-v2:0
#
# Env: AWS_PROFILE (default: default), AWS_REGION (default: ap-southeast-2)
# Anthropic FTU env (optional overrides):
#   BEDROCK_FTU_COMPANY, BEDROCK_FTU_WEBSITE, BEDROCK_FTU_USE_CASES

set -euo pipefail
export PATH="${HOME}/.local/bin:${PATH}"

PROFILE="${AWS_PROFILE:-default}"
REGION="${AWS_REGION:-ap-southeast-2}"
if [[ $# -eq 0 ]]; then
  MODELS=(anthropic.claude-haiku-5-5 amazon.titan-embed-text-v2:0)
else
  MODELS=("$@")
fi

FTU_COMPANY="${BEDROCK_FTU_COMPANY:-agentic-runtime}"
FTU_WEBSITE="${BEDROCK_FTU_WEBSITE:-https://github.com/}"
FTU_USE_CASES="${BEDROCK_FTU_USE_CASES:-Internal dev: agentic runtime LLM smoke tests and tooling.}"

echo "Profile=$PROFILE Region=$REGION"

ftu_json=$(printf '{"companyName":"%s","companyWebsite":"%s","intendedUsers":"0","industryOption":"Software","otherIndustryOption":"","useCases":"%s"}' \
  "$FTU_COMPANY" "$FTU_WEBSITE" "$FTU_USE_CASES")
ftu_b64=$(printf '%s' "$ftu_json" | base64 -w0)

echo "== Step 1: Anthropic first-time use (PutUseCaseForModelAccess) =="
if aws bedrock get-use-case-for-model-access --region "$REGION" --profile "$PROFILE" >/dev/null 2>&1; then
  echo "FTU already on file."
else
  aws bedrock put-use-case-for-model-access \
    --region "$REGION" \
    --profile "$PROFILE" \
    --form-data "$ftu_b64" \
    --cli-binary-format base64
  echo "FTU submitted."
fi

for model_id in "${MODELS[@]}"; do
  echo ""
  echo "== Model: $model_id =="
  offer_token=""
  if ! offers_out=$(aws bedrock list-foundation-model-agreement-offers \
    --model-id "$model_id" \
    --region "$REGION" \
    --profile "$PROFILE" \
    --query 'offers[0].offerToken' \
    --output text 2>&1); then
    echo "No agreement API for this model ($offers_out)."
  else
    offer_token="$offers_out"
  fi

  if [[ -z "$offer_token" || "$offer_token" == "None" ]]; then
    echo "Skip agreement (first-party or already entitled)."
  else
    echo "== Step 2: CreateFoundationModelAgreement =="
    if aws bedrock create-foundation-model-agreement \
      --model-id "$model_id" \
      --offer-token "$offer_token" \
      --region "$REGION" \
      --profile "$PROFILE" 2>&1; then
      echo "Agreement created or already active."
    else
      echo "Agreement step failed (see above). Error 002 = account/project cannot use Bedrock yet."
    fi
  fi

  echo "== Step 3: GetFoundationModelAvailability =="
  aws bedrock get-foundation-model-availability \
    --model-id "$model_id" \
    --region "$REGION" \
    --profile "$PROFILE" \
    --query '[authorizationStatus,entitlementAvailability,agreementAvailability.status]' \
    --output text
done

echo ""
echo "== Step 4: Quick invoke (Haiku 5.5 inference profile) =="
aws bedrock-runtime converse \
  --region "$REGION" \
  --profile "$PROFILE" \
  --model-id au.anthropic.claude-haiku-5-5 \
  --messages '[{"role":"user","content":[{"text":"ping"}]}]' \
  --inference-config '{"maxTokens":8}' \
  --output json 2>&1 | head -20 || true

echo ""
echo "If you still see Error 002: enable Bedrock for this project (AWS Settings:"
echo "upgrade paid plan / billing) — CLI cannot lift that account gate."