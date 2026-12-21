#!/usr/bin/env bash
# Create ARTHA's Azure resources (idempotent: re-running skips what exists).
#
#   ALERT_EMAIL=you@example.com bash deploy/azure_create.sh
#
# Creates, in resource group $RG ($LOCATION):
#   * a static Standard public IP and a network security group
#     (SSH only from this machine's current public IP; HTTP/HTTPS from anywhere,
#     needed for Caddy's automatic TLS certificate and the site itself);
#   * a B1s Ubuntu 24.04 VM (the free-tier size) with a 64 GB Premium SSD
#     (the free-tier P6 size), your SSH public key, no password login;
#   * a StorageV2 account (LRS, TLS 1.2, no public blob access) with a private
#     container for the nightly encrypted database dumps;
#   * optionally a monthly cost budget that emails ALERT_EMAIL at 80% / 100%.
#
# Region: the Azure for Students subscription's policy allows only eastasia,
# indiasouthcentral, malaysiawest, indonesiacentral and koreacentral, so the
# default is indiasouthcentral (closest to NSE / Kite).
#
# Needs: `az login` done by you (this script never handles credentials).
set -euo pipefail

RG="${RG:-artha-rg}"
LOCATION="${LOCATION:-indiasouthcentral}"
VM="${VM:-artha-vm}"
SIZE="${SIZE:-Standard_B1s}"
ADMIN_USER="${ADMIN_USER:-artha}"
SSH_KEY="${SSH_KEY:-$HOME/.ssh/id_ed25519_new.pub}"
IMAGE="${IMAGE:-Canonical:ubuntu-24_04-lts:server:latest}"
IP_NAME="${IP_NAME:-artha-ip}"
NSG="${NSG:-artha-nsg}"
CONTAINER="${CONTAINER:-artha-backups}"
BUDGET_AMOUNT="${BUDGET_AMOUNT:-5}"
ALERT_EMAIL="${ALERT_EMAIL:-}"
# SSH source: your current IP (default), or "Internet" to allow GitHub-hosted
# deploys. With "Internet", logins are still keys only, and the deploy key is
# locked to /opt/artha/bin/ssh-gate (see deploy/provision_vm.sh).
SSH_SOURCE="${SSH_SOURCE:-}"
TAGS=(app=artha)

say() { printf '\n\033[1m== %s\033[0m\n' "$*"; }
exists() { "$@" >/dev/null 2>&1; }

[[ -f "$SSH_KEY" ]] || { echo "SSH public key not found: $SSH_KEY (set SSH_KEY=...)" >&2; exit 1; }
SUB_ID="$(az account show --query id -o tsv)"
SUB_NAME="$(az account show --query name -o tsv)"
MY_IP="$(curl -fsS https://api.ipify.org)"
SSH_FROM="${SSH_SOURCE:-$MY_IP/32}"
# Globally unique, stable storage-account name derived from the subscription.
STORAGE="${STORAGE:-artha$(printf '%s' "$SUB_ID" | shasum -a 256 | cut -c1-12)}"

say "Plan"
cat <<EOF
Subscription : $SUB_NAME
Region       : $LOCATION
Group        : $RG
VM           : $VM ($SIZE, Ubuntu 24.04, 64 GB Premium SSD, user '$ADMIN_USER', key $SSH_KEY)
Public IP    : $IP_NAME (static)
Firewall     : 22 from $SSH_FROM; 80 and 443 from anywhere
Storage      : $STORAGE / container '$CONTAINER' (private)
Budget       : ${ALERT_EMAIL:+\$$BUDGET_AMOUNT/month, alerts to $ALERT_EMAIL}${ALERT_EMAIL:-skipped (set ALERT_EMAIL to enable)}
EOF
if [[ "${YES:-}" != "1" ]]; then
  read -r -p "Create these resources? [y/N] " ok
  [[ "$ok" == "y" || "$ok" == "Y" ]] || { echo "Aborted."; exit 1; }
fi

say "Registering resource providers (one-time)"
for ns in Microsoft.Compute Microsoft.Network Microsoft.Storage Microsoft.Consumption; do
  state="$(az provider show -n "$ns" --query registrationState -o tsv 2>/dev/null || echo NotRegistered)"
  if [[ "$state" != "Registered" ]]; then
    echo "  $ns: $state -> registering"
    az provider register -n "$ns" --wait >/dev/null
  else
    echo "  $ns: Registered"
  fi
done

say "Resource group"
az group create -n "$RG" -l "$LOCATION" --tags "${TAGS[@]}" -o none

say "Static public IP"
exists az network public-ip show -g "$RG" -n "$IP_NAME" || \
  az network public-ip create -g "$RG" -n "$IP_NAME" -l "$LOCATION" --sku Standard \
    --allocation-method Static --version IPv4 --tags "${TAGS[@]}" -o none

say "Network security group"
exists az network nsg show -g "$RG" -n "$NSG" || \
  az network nsg create -g "$RG" -n "$NSG" -l "$LOCATION" --tags "${TAGS[@]}" -o none
# SSH rule is updated every run (follows this machine's IP unless SSH_SOURCE=Internet).
az network nsg rule create -g "$RG" --nsg-name "$NSG" -n AllowSSHFromAdmin --priority 100 \
  --access Allow --protocol Tcp --direction Inbound --source-address-prefixes "$SSH_FROM" \
  --destination-port-ranges 22 -o none
az network nsg rule create -g "$RG" --nsg-name "$NSG" -n AllowHTTP --priority 110 \
  --access Allow --protocol Tcp --direction Inbound --source-address-prefixes Internet \
  --destination-port-ranges 80 -o none
az network nsg rule create -g "$RG" --nsg-name "$NSG" -n AllowHTTPS --priority 120 \
  --access Allow --protocol Tcp --direction Inbound --source-address-prefixes Internet \
  --destination-port-ranges 443 -o none

say "Virtual machine"
if exists az vm show -g "$RG" -n "$VM"; then
  echo "  $VM already exists"
else
  az vm create -g "$RG" -n "$VM" -l "$LOCATION" --image "$IMAGE" --size "$SIZE" \
    --admin-username "$ADMIN_USER" --ssh-key-values "$SSH_KEY" --authentication-type ssh \
    --public-ip-address "$IP_NAME" --nsg "$NSG" \
    --os-disk-size-gb 64 --storage-sku Premium_LRS \
    --tags "${TAGS[@]}" -o none
fi

say "Backup storage"
exists az storage account show -g "$RG" -n "$STORAGE" || \
  az storage account create -g "$RG" -n "$STORAGE" -l "$LOCATION" --sku Standard_LRS --kind StorageV2 \
    --min-tls-version TLS1_2 --allow-blob-public-access false --https-only true \
    --tags "${TAGS[@]}" -o none
KEY="$(az storage account keys list -g "$RG" -n "$STORAGE" --query '[0].value' -o tsv)"
az storage container create --name "$CONTAINER" --account-name "$STORAGE" --account-key "$KEY" \
  --public-access off -o none

if [[ -n "$ALERT_EMAIL" ]]; then
  say "Monthly budget"
  start="$(date -u +%Y-%m-01)"
  end="$(date -u -v+1y +%Y-%m-01 2>/dev/null || date -u -d '+1 year' +%Y-%m-01)"
  body=$(cat <<JSON
{"properties":{"category":"Cost","amount":$BUDGET_AMOUNT,"timeGrain":"Monthly",
 "timePeriod":{"startDate":"${start}T00:00:00Z","endDate":"${end}T00:00:00Z"},
 "notifications":{
  "actual80":{"enabled":true,"operator":"GreaterThan","threshold":80,"contactEmails":["$ALERT_EMAIL"]},
  "actual100":{"enabled":true,"operator":"GreaterThan","threshold":100,"contactEmails":["$ALERT_EMAIL"]}}}}
JSON
)
  if ! az rest --method put \
      --url "https://management.azure.com/subscriptions/$SUB_ID/providers/Microsoft.Consumption/budgets/artha-budget?api-version=2023-05-01" \
      --body "$body" -o none; then
    echo "  Budget could not be created here; add one in the portal (Cost Management → Budgets)." >&2
  fi
fi

IP="$(az network public-ip show -g "$RG" -n "$IP_NAME" --query ipAddress -o tsv)"
say "Done"
cat <<EOF
Public IP    : $IP
SSH          : ssh $ADMIN_USER@$IP
Storage      : $STORAGE (container $CONTAINER)
Next         : point your .dev domain's A record at $IP (Namecheap → Advanced DNS),
               then run deploy/provision_vm.sh on the VM.
The storage key is NOT printed; the backup setup reads it with
  az storage account keys list -g $RG -n $STORAGE
EOF
