package com.at2i.node;

import java.io.BufferedReader;
import java.io.IOException;
import java.io.InputStream;
import java.io.InputStreamReader;
import java.io.OutputStream;
import java.net.InetSocketAddress;
import java.net.ServerSocket;
import java.net.Socket;
import java.nio.charset.StandardCharsets;
import java.util.HashMap;
import java.util.Map;

public class TinyHttp {

    private static final int MAX_BODY_BYTES = 32 * 1024 * 1024;

    public interface Handler {
        Answer handle(Request request);
    }

    public static class Request {
        public String method = "";
        public String path = "";
        public String remoteHost = "";
        public Map<String, String> headers = new HashMap<String, String>();
        public byte[] body = new byte[0];
    }

    public static class Answer {
        public int code = 200;
        public String type = "application/json; charset=utf-8";
        public byte[] body = new byte[0];

        public static Answer json(String text) {
            Answer answer = new Answer();
            answer.body = text.getBytes(StandardCharsets.UTF_8);
            return answer;
        }

        public static Answer jsonError(int code, String message) {
            Answer answer = new Answer();
            answer.code = code;
            String safe = message == null ? "" : message.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", " ").replace("\r", "");
            answer.body = ("{\"error\":\"" + safe + "\"}").getBytes(StandardCharsets.UTF_8);
            return answer;
        }

        public static Answer html(byte[] page) {
            Answer answer = new Answer();
            answer.type = "text/html; charset=utf-8";
            answer.body = page;
            return answer;
        }

        public static Answer image(byte[] data) {
            Answer answer = new Answer();
            answer.type = "image/png";
            answer.body = data;
            return answer;
        }
    }

    private final ServerSocket socket;
    private final Handler handler;
    private Thread worker;

    public TinyHttp(int port, Handler handler) throws IOException {
        this(port, false, handler);
    }

    public TinyHttp(int port, boolean bindAll, Handler handler) throws IOException {
        this.handler = handler;
        this.socket = new ServerSocket();
        this.socket.setReuseAddress(true);
        String host = bindAll ? "0.0.0.0" : "127.0.0.1";
        this.socket.bind(new InetSocketAddress(host, port));
    }

    public int port() {
        return socket.getLocalPort();
    }

    public void start() {
        worker = new Thread(new Runnable() {
            @Override
            public void run() {
                accept();
            }
        });
        worker.setDaemon(true);
        worker.start();
    }

    public void stop() {
        try {
            socket.close();
        } catch (IOException ignored) {
        }
    }

    private void accept() {
        while (!socket.isClosed()) {
            try {
                final Socket client = socket.accept();
                Thread thread = new Thread(new Runnable() {
                    @Override
                    public void run() {
                        serve(client);
                    }
                });
                thread.setDaemon(true);
                thread.start();
            } catch (IOException error) {
                return;
            }
        }
    }

    private static String readLine(InputStream input) throws IOException {
        java.io.ByteArrayOutputStream line = new java.io.ByteArrayOutputStream();
        int value;
        while ((value = input.read()) >= 0) {
            if (value == '\n') {
                break;
            }
            if (value != '\r') {
                line.write(value);
            }
        }
        if (value < 0 && line.size() == 0) {
            return null;
        }
        return new String(line.toByteArray(), StandardCharsets.UTF_8);
    }

    private void serve(Socket client) {
        try {
            client.setSoTimeout(300000);
            client.setSendBufferSize(65536);
            InputStream raw = client.getInputStream();
            Request request = new Request();
            if (client.getInetAddress() != null) {
                request.remoteHost = client.getInetAddress().getHostAddress();
            }
            String line = readLine(raw);
            if (line == null) {
                client.close();
                return;
            }
            String[] parts = line.split(" ");
            if (parts.length >= 2) {
                request.method = parts[0];
                request.path = parts[1];
            }
            String header;
            int length = 0;
            while ((header = readLine(raw)) != null && !header.isEmpty()) {
                int colon = header.indexOf(':');
                if (colon > 0) {
                    String name = header.substring(0, colon).trim().toLowerCase();
                    String value = header.substring(colon + 1).trim();
                    request.headers.put(name, value);
                    if (name.equals("content-length")) {
                        try {
                            length = Integer.parseInt(value);
                        } catch (NumberFormatException error) {
                            length = 0;
                        }
                    }
                }
            }
            if (length > MAX_BODY_BYTES) {
                Answer big = Answer.jsonError(413, "request body too large");
                OutputStream output = client.getOutputStream();
                output.write(("HTTP/1.1 413 Payload Too Large\r\nContent-Type: application/json; charset=utf-8\r\nContent-Length: "
                        + big.body.length + "\r\nConnection: close\r\n\r\n").getBytes(StandardCharsets.UTF_8));
                output.write(big.body);
                output.flush();
                client.close();
                return;
            }
            if (length > 0) {
                byte[] body = new byte[length];
                int read = 0;
                while (read < length) {
                    int got = raw.read(body, read, length - read);
                    if (got < 0) {
                        break;
                    }
                    read += got;
                }
                request.body = body;
            }
            Answer answer = handler.handle(request);
            OutputStream output = client.getOutputStream();
            output.write(("HTTP/1.1 " + answer.code + " OK\r\n"
                    + "Content-Type: " + answer.type + "\r\n"
                    + "Content-Length: " + answer.body.length + "\r\n"
                    + "X-Content-Type-Options: nosniff\r\n"
                    + "Cache-Control: no-store\r\n"
                    + "Connection: close\r\n\r\n").getBytes(StandardCharsets.UTF_8));
            output.write(answer.body);
            output.flush();
            client.close();
        } catch (IOException error) {
            try {
                client.close();
            } catch (IOException ignored) {
            }
        }
    }
}
