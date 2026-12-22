// Optional accuracy comparator for the original Whistle engine. Requires the
// matching Cactus 4.2.2 headers and static library. No dependency in the port.
#include "cactus.h"
#include <cstdint>
#include <fstream>
#include <iostream>
#include <vector>
int main(int argc,char** argv) {
    if(argc!=2) return 1;
    std::ifstream model(argv[1],std::ios::binary|std::ios::ate);
    if(!model || model.tellg()!=16919407) return 2;
    std::vector<unsigned char> bytes(model.tellg());
    model.seekg(0);
    if(!model.read(reinterpret_cast<char*>(bytes.data()),bytes.size()) ||
       cactus_load(bytes.data(),bytes.size())<0) return 3;
    cactus_set_threads(4);
    char lang[3]={};
    std::uint32_t length;
    std::vector<char> out(65536);
    while(std::cin.read(lang,2)){
        if(!std::cin.read(reinterpret_cast<char*>(&length),4) || length>128000) return 4;
        std::vector<float> pcm(length);
        if(!std::cin.read(reinterpret_cast<char*>(pcm.data()),length*sizeof(float))) return 5;
        int rc=cactus_transcribe(pcm.data(),length,lang,nullptr,0,out.data(),out.size());
        if(rc<0) return 6;
        std::cout << out.data() << std::endl;
    }
}
