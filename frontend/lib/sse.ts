// Minimal server-sent events parser (https://html.spec.whatwg.org/#event-stream-interpretation).
// EventSource only supports GET, and /chat is a POST: the stream is read with fetch instead.

export interface SseMessage {
  event: string;
  data: string;
}

/** Feed it the decoded text as it arrives; it returns the messages completed so far. */
export class SseParser {
  private buffer = "";

  push(chunk: string): SseMessage[] {
    // A "\r\n" split across two chunks is rejoined in the buffer before being normalised.
    this.buffer = (this.buffer + chunk).replace(/\r\n/g, "\n");
    const messages: SseMessage[] = [];
    let end = this.buffer.indexOf("\n\n");
    while (end !== -1) {
      const message = parseBlock(this.buffer.slice(0, end));
      if (message) messages.push(message);
      this.buffer = this.buffer.slice(end + 2);
      end = this.buffer.indexOf("\n\n");
    }
    return messages;
  }
}

function parseBlock(block: string): SseMessage | null {
  let event = "message";
  const data: string[] = [];
  for (const line of block.split("\n")) {
    // Blank lines and ":" comments (keep-alives) carry nothing.
    if (!line || line.startsWith(":")) continue;
    const colon = line.indexOf(":");
    const field = colon === -1 ? line : line.slice(0, colon);
    let value = colon === -1 ? "" : line.slice(colon + 1);
    if (value.startsWith(" ")) value = value.slice(1);
    if (field === "event") event = value;
    else if (field === "data") data.push(value);
  }
  return data.length > 0 ? { event, data: data.join("\n") } : null;
}
