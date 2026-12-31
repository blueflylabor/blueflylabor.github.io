#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
cache="$PWD/.jekyll-local"
mkdir -p "$cache/gems" "$cache/downloads"
if ! command -v jekyll >/dev/null 2>&1; then
  echo "请先安装 Ruby 和 Jekyll 4。"
  exit 1
fi
if [ ! -f "$cache/gems/specifications/jekyll-seo-tag-2.8.0.gemspec" ]; then
  for package in jekyll-seo-tag-2.8.0 jekyll-feed-0.17.0 jekyll-paginate-1.1.0 jekyll-sitemap-1.4.0 jekyll-archives-2.3.0; do
    curl -fsSL "https://rubygems.org/downloads/$package.gem" -o "$cache/downloads/$package.gem"
    gem install --local "$cache/downloads/$package.gem" --install-dir "$cache/gems" --ignore-dependencies --no-document
  done
fi
system_gems="$(gem env gempath)"
export GEM_PATH="$cache/gems:$system_gems"
export JEKYLL_NO_BUNDLER_REQUIRE=true
action="${1:-serve}"
case "$action" in
  build|serve) if [ "$#" -gt 0 ]; then shift; fi ;;
  *) echo "用法：sh _scripts/jekyll-local.sh [build|serve] [参数]"; exit 1 ;;
esac
exec jekyll "$action" --config _config.yml,_config.local.yml --destination "$cache/site" "$@"
