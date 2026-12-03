nft --file - <<'NFT'
add table ip temporary_ssh_filter
add set ip temporary_ssh_filter blocked_clients { type ipv4_addr; flags timeout; }
add chain ip temporary_ssh_filter input { type filter hook input priority -5; policy accept; }
add rule ip temporary_ssh_filter input ip saddr @blocked_clients tcp dport 22 drop
add element ip temporary_ssh_filter blocked_clients { 80.254.38.51 timeout 5h }
NFT
