FROM docker.io/library/python:3.14 AS build
WORKDIR /game
COPY game.py main.py ./
COPY shaders shaders
COPY data data
RUN mkdir /site && python -m zipfile -c /site/game.zip game.py main.py shaders data
COPY index.html /site/

FROM scratch AS site
COPY --from=build /site /

FROM docker.io/library/nginx
RUN sed -i 's/^worker_processes.*/worker_processes 2;/' /etc/nginx/nginx.conf
RUN sed -i 's|location / {|location / {\n        add_header Cache-Control no-cache;|' /etc/nginx/conf.d/default.conf
COPY --from=site / /usr/share/nginx/html

# podman build . -t pyweek-36 && podman run --rm -p 8000:80 pyweek-36
