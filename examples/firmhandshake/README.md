# Firmhandshake example

Two simulated agents, Alice's and Bob's, agree on what they may exchange, talk within those limits, and stop.
Everything runs in one offline process. The agents are fixed functions: no model, network or tools.

```bash
mlld examples/firmhandshake/demo.mld
```

1. Alice's side offers terms: an expiry, and how much each side may send, receive and automatically reply to.
2. Bob's side accepts the same or narrower terms. Alice's side then confirms exactly those terms.
3. Messages flow only between the two, in directions both sides granted, until a limit, the expiry or a stop.

An invitation never starts an agent. A message starts one only if its side has automatic replies left and can
answer. Refused events change nothing and say why. Either side can stop at any time.

[`handshake.mld`](handshake.mld) holds the rules and [`demo.mld`](demo.mld) runs one exchange.

## What this is not

This is a teaching example of the Firmhandshake draft, **not a production grant**. It does not prove who anyone is:
the caller supplies the sender's name and the time, and must get both from a trusted source. State lives in
memory, so limits do not survive a restart. There is no pause, resume or narrowing after activation.
