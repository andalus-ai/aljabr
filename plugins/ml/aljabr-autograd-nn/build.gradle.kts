plugins {
    `java-library`
}

dependencies {
    api(project(":plugins:ml:aljabr-autograd"))
    api(project(":plugins:ml:aljabr-nn"))
    testImplementation(project(":backend:cpu:aljabr-backend-cpu"))
    testImplementation(project(":backend:metal:aljabr-backend-metal"))
    testImplementation(project(":plugins:ml:aljabr-optim"))
}
