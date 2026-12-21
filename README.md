# pi-nous

Nous Portal provider extension for pi.

## Install

```bash
pi install npm:@ravshansbox/pi-nous
```

Add `-l` to install it in project settings.

## Usage

Pi loads the extension from `./index.ts` and registers a `nous` provider backed by the Nous Portal OAuth flow and inference API.

For example, choose a Nous model in pi, sign in through the device-flow prompt, and the extension will mint an agent key before sending requests to `https://inference-api.nousresearch.com/v1`.

## Development

```bash
pnpm install
pnpm run check
```

## Releases

A push to `main` that passes the release checks creates a release, even for docs or CI changes. Features and breaking changes keep their usual version bumps; other changes get a patch release. Rapid pushes can be combined into one release.
