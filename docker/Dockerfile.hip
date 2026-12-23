ARG BASE=rocm/dev-ubuntu-24.04:6.2.4-complete
FROM $BASE

ARG NPROCS=4

RUN apt-get update && apt-get install --no-install-recommends -yq \
        build-essential \
        ccache \
        cmake \
        curl \
        git \
        libopenmpi-dev \
        libgtest-dev \
        wget \
    && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

ENV PATH=/opt/rocm/bin:$PATH

RUN KEYDUMP_URL=https://cloud1.cees.ornl.gov/download && \
    KEYDUMP_FILE=keydump && \
    wget --quiet ${KEYDUMP_URL}/${KEYDUMP_FILE} && \
    wget --quiet ${KEYDUMP_URL}/${KEYDUMP_FILE}.sig && \
    gpg --import ${KEYDUMP_FILE} && \
    gpg --verify ${KEYDUMP_FILE}.sig ${KEYDUMP_FILE} && \
    rm ${KEYDUMP_FILE}*

# Install Kokkos
ARG KOKKOS_VERSION=4.5.00
ENV KOKKOS_DIR=/opt/kokkos
ARG KOKKOS_OPTIONS="-DCMAKE_CXX_STANDARD=20 -DKokkos_ENABLE_SERIAL=ON -DKokkos_ENABLE_CUDA=ON"
RUN KOKKOS_URL=https://github.com/kokkos/kokkos/archive/${KOKKOS_VERSION}.tar.gz && \
    KOKKOS_ARCHIVE=kokkos-${KOKKOS_VERSION}.tar.gz && \
    SCRATCH_DIR=/scratch && mkdir -p ${SCRATCH_DIR} && cd ${SCRATCH_DIR} && \
    wget --quiet ${KOKKOS_URL} --output-document=${KOKKOS_ARCHIVE} && \
    mkdir -p kokkos && \
    tar -xf ${KOKKOS_ARCHIVE} -C kokkos --strip-components=1 && \
    cd kokkos && \
    cmake -B build -D CMAKE_BUILD_TYPE=Release -D CMAKE_CXX_COMPILER=hipcc -D CMAKE_INSTALL_PREFIX=${KOKKOS_DIR} ${KOKKOS_OPTIONS} .. && \
    cmake --build build -j${NPROCS} && \
    cmake --install build && \
    rm -rf ${SCRATCH_DIR}
