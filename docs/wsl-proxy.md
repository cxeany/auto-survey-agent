# WSL2 proxy helper (optional)

If your LLM or Tavily traffic must go through an HTTP proxy on the Windows host, set `http_proxy` / `https_proxy` in your shell. Do **not** commit host-specific IPs.

## Example functions for `~/.bashrc`

Replace `YOUR_WINDOWS_HOST` with the address that reaches your proxy host from WSL (many setups use the IP from `/etc/resolv.conf` `nameserver`, or a fixed host LAN IP). Replace `PORT` with your proxy port.

```bash
proxy_on() {
  local host_ip="${WSL_PROXY_HOST:-YOUR_WINDOWS_HOST}"
  local port="${WSL_PROXY_PORT:-7897}"
  export http_proxy="http://${host_ip}:${port}"
  export https_proxy="http://${host_ip}:${port}"
  export HTTP_PROXY="$http_proxy"
  export HTTPS_PROXY="$https_proxy"
  export no_proxy="localhost,127.0.0.1,::1"
  export NO_PROXY="$no_proxy"
  unset all_proxy ALL_PROXY
  echo "Proxy ON -> ${http_proxy}"
}

proxy_off() {
  unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY
  unset no_proxy NO_PROXY all_proxy ALL_PROXY
  echo "Proxy OFF"
}

proxy_check() {
  env | grep -i proxy
}
```

Quick connectivity check (adjust proxy URL):

```bash
curl -I -x "$http_proxy" https://api.tavily.com
```

## Python / LiteLLM

Ensure `http_proxy` and `https_proxy` are exported **before** starting your Python process so `requests` and downstream HTTP clients honor them.
