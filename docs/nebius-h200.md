# M1 on a Nebius preemptible H200

Same job as docs/runpod-h200.md (response generation only, ~25M tokens, output ~300 MB to the
private dataset repo), on a Nebius preemptible VM reached over SSH. Facts below are from
docs.nebius.com (pricing, preemptible VMs, quotas, boot images, spot prices), read 2026-11-29.

## Price and limits you should know

- H200 on-demand is $5.40/GPU-hour. Preemptible is "from $0.79" and **variable**: it can change every
  15 minutes and isn't capped, so set a max price (step 3).
- Preemption: Nebius sends SIGTERM, stops the VM 60 seconds later, and **keeps the disks**. You
  start it again yourself. The dynamic public IP changes on restart.
- Our bootstrap uploads finished rows to Hugging Face every 20 minutes and resumes from the disk
  (or from that upload on a new VM), so a preemption loses at most one 500-row chunk (~15 minutes).
- A stopped VM costs nothing for compute, but its disk is billed (~$0.02/hour for 250 GiB).

## Steps

1. **Re-stage** (once; the bootstrap changed since the last staging). On the Spark:
   ```bash
   cd ~/projects/veer/speed-heads && git pull && source env/spark.env.sh && . .venv-vllm/bin/activate
   export HF_TOKEN=hf_...   # your write token
   python scripts/cloud/stage_inputs.py
   ```
2. **Quota and price.** Administration → Limits → Quotas → Compute: check "Preemptible VMs" (default 8)
   and H200 in your region. Default H200 quota is 32 in `eu-north1`, 8 in `eu-west1` and 0 in
   `us-central1`, so use `eu-north1` unless the price cards say otherwise. If you need more, use the
   row's menu → Change quota (needs the admin role). The **Preemptible VM spot prices** cards on the
   console home show the current lowest H200 price and its region.
3. **SSH key** (on your Mac):
   ```bash
   ssh-keygen -t ed25519 -f ~/.ssh/nebius_h200 -N "" && cat ~/.ssh/nebius_h200.pub
   ```
4. **Create the VM:** Compute → Virtual machines → Create resource → Virtual machine.
   - Compute: **With GPUs**, VM type **Preemptible**, platform **NVIDIA H200 NVLink** (`gpu-h200-sxm`),
     the 1-GPU preset.
   - Max price: create a pricing policy with a cap, for example **$2.00 per GPU-hour** (or pick
     "Follows spot price" for no cap). Above the cap the VM stops, and you start it again later.
   - Storage: boot image **Ubuntu 24.04 LTS for NVIDIA GPUs (CUDA 13)** (`ubuntu24.04-cuda13.0`,
     driver 580, the one Nebius recommends for H200), Network SSD, **250 GiB**.
   - Network: public IP, dynamic.
   - Configuration: username (not `root` or `admin`), paste the `.pub` key from step 3.
5. **Start** (from your Mac; the IP is on the VM's page):
   ```bash
   ssh -i ~/.ssh/nebius_h200 <username>@<public-ip>
   ```
   then in the VM:
   ```bash
   export HF_TOKEN=hf_...   # your token
   command -v uv >/dev/null || curl -LsSf https://astral.sh/uv/install.sh | sh; export PATH="$HOME/.local/bin:$PATH"
   bash "$(uv run --no-project --with 'huggingface_hub>=2,<3' python -c "from huggingface_hub import hf_hub_download as d; print(d('veermshah/speed-heads-data','code/bootstrap.sh',repo_type='dataset'))")"
   ```
   It works in `~/sh-work`, runs generation in the background (closing SSH doesn't stop it) and
   follows the log. Progress any time: `bash ~/sh-work/status.sh`.
6. **After a preemption:** Compute → Virtual machines → your VM → **Start**, SSH to the new IP, and paste
   the step 5 commands again. It skips finished work and resumes.
   The script also sets a cost guard: a hard poweroff 11 hours after boot (`SH_MAX_HOURS`), and a
   watcher that powers the VM off a minute after DONE, or 15 minutes after generation stops without
   DONE. Restarting after a preemption is a new boot, so re-running the script sets a fresh timer.
   Powered off means no compute charge, but the disk still bills until you delete it.
7. **When it prints `SPEED HEADS GENERATION DONE`:** delete the VM (Compute → Virtual machines → your
   VM → Delete). Then open the disks list under Compute and delete the boot disk if it's still
   there, because disks are billed until deleted. The pricing policy costs nothing and can stay.

## Time and cost (estimate)

Setup 20 to 30 minutes, then 3.5 to 7 hours of generation at an estimated 1,000 to 2,000 tok/s (the
first `chunk` line shows the real speed). At $0.79 to $2.00 per hour that's about **$3 to $16**,
plus pennies of disk. At the on-demand $5.40 it would be about $22 to $43.

Back on the Spark afterwards: `python scripts/cloud/pull_outputs.py`.
