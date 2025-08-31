import torch
from torch import nn
import torchvision
import math

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class ChannelAttention(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(ChannelAttention, self).__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(in_channels, in_channels // reduction_ratio),
            nn.ReLU(inplace=True),
            nn.Linear(in_channels // reduction_ratio, in_channels)
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * self.sigmoid(y)


class SpatialAttention(nn.Module):
    def __init__(self):
        super(SpatialAttention, self).__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size=7, padding=3)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        max_pool = torch.max(x, dim=1, keepdim=True)[0]
        avg_pool = torch.mean(x, dim=1, keepdim=True)
        y = torch.cat([max_pool, avg_pool], dim=1)
        y = self.conv(y)
        return x * self.sigmoid(y)

class CBAM(nn.Module):
    def __init__(self, in_channels, reduction_ratio=16):
        super(CBAM, self).__init__()
        self.channel_attention = ChannelAttention(in_channels, reduction_ratio)
        self.spatial_attention = SpatialAttention()

    def forward(self, x):
        x = self.channel_attention(x)
        x = self.spatial_attention(x)
        return x


class Encoder(nn.Module):
    """
    Encoder.
    """

    def __init__(self, encoded_image_size=14, dropout: float = 0.1, num_classes=7):
        super(Encoder, self).__init__()
        self.enc_image_size = encoded_image_size

        # resnet = torchvision.models.resnet101()   # pretrained ImageNet ResNet-101   #2048
        # resnet = torchvision.models.resnet152()   #2048
        # resnet = torchvision.models.shufflenet_v2_x2_0()   #976
        resnet = torchvision.models.regnet_y_16gf()   #3024
        # resnet = torchvision.models.vit_b_32()   #768
        # resnet = torchvision.models.vit_b_16()   #768
        # resnet = torchvision.models.swin_v2_b()   #1024



        # Remove linear and pool layers (since we're not doing classification)
        modules = list(resnet.children())[:-2]
        self.resnet = nn.Sequential(*modules)

        # Resize image to fixed size to allow input images of variable size
        self.adaptive_pool = nn.AdaptiveAvgPool2d((encoded_image_size, encoded_image_size))
        self.Conv = nn.Conv2d(3024, 256, kernel_size=1, stride=1, padding=0)

        self.classifier = nn.Sequential(
            nn.Linear(8 * 8 * 256, 2048),
            nn.ReLU(True),
            nn.Dropout(p=0.1),

            nn.Linear(2048, 512),
            nn.ReLU(True),
            nn.Dropout(p=0.1),

            nn.Linear(512, 7),

        )

        self.fine_tune()
        # self.CBAM = CBAM(768)

    def forward(self, images):
        """
        Forward propagation.

        :param images: images, a tensor of dimensions (batch_size, 3, image_size, image_size)
        :return: encoded images
        """
        out = self.resnet(images)  # (batch_size, 2048, image_size/32, image_size/32)

        labels = self.Conv(out)
        labels = torch.flatten(labels, 1)
        labels = self.classifier(labels)

        out = self.adaptive_pool(out)  # (batch_size, 2048, encoded_image_size, encoded_image_size)
        # out = self.CBAM(out)

        out = out.permute(0, 2, 3, 1)  # (batch_size, encoded_image_size, encoded_image_size, 2048)
        return out, labels

    def fine_tune(self, fine_tune=True):
        """
        Allow or prevent the computation of gradients for convolutional blocks 2 through 4 of the encoder.

        :param fine_tune: Allow?
        """
        for p in self.resnet.parameters():
            p.requires_grad = False
        # If fine-tuning, only fine-tune convolutional blocks 2 through 4
        for c in list(self.resnet.children())[5:]:
            for p in c.parameters():
                p.requires_grad = fine_tune


class Attention1(nn.Module):
    """
    Attention Network.
    """

    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        """
        :param encoder_dim: feature size of encoded images
        :param decoder_dim: size of decoder's RNN
        :param attention_dim: size of the attention network
        """
        super(Attention1, self).__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)  # linear layer to transform encoded image
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)  # linear layer to transform decoder's output
        self.full_att = nn.Linear(attention_dim, 1)  # linear layer to calculate values to be softmax-ed
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)  # softmax layer to calculate weights

    def forward(self, encoder_out, decoder_hidden):
        """
        Forward propagation.

        :param encoder_out: encoded images, a tensor of dimension (batch_size, num_pixels, encoder_dim)
        :param decoder_hidden: previous decoder output, a tensor of dimension (batch_size, decoder_dim)
        :return: attention weighted encoding, weights
        """
        att1 = self.encoder_att(encoder_out)  # (batch_size, num_pixels, attention_dim)
        att2 = self.decoder_att(decoder_hidden)  # (batch_size, attention_dim)
        # print(att1.shape)
        # print(att2.unsqueeze(1).shape)
        att = self.full_att(self.relu(att1 + att2.unsqueeze(1))).squeeze(2)  # (batch_size, num_pixels)
        alpha = self.softmax(att)  # (batch_size, num_pixels)
        # attention_weighted_encoding = (encoder_out * alpha.unsqueeze(2)).sum(dim=1)  # (batch_size, encoder_dim)
        attention_weighted_encoding = (att1 * alpha.unsqueeze(2)).sum(dim=1)  # (batch_size, attention_dim)


        return attention_weighted_encoding, alpha



class Attention2(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super(Attention2, self).__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)  # linear layer to transform encoded image
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)  # linear layer to transform decoder's output

        self.kv = nn.Linear(attention_dim, attention_dim * 2)
        self.full_att = nn.Linear(784, 1)  # linear layer to calculate values to be softmax-ed
        self.num_heads = 4
        self.softmax = nn.Softmax(dim=1)  # softmax layer to calculate weights


    def forward(self, encoder_out, decoder_hidden):

        encoder_out = self.encoder_att(encoder_out)  # (batch_size, num_pixels, attention_dim)
        decoder_hidden = self.decoder_att(decoder_hidden)  # (batch_size, attention_dim)
        B, N, C = encoder_out.shape
        query = decoder_hidden.unsqueeze(1).expand_as(encoder_out)
        query = query.reshape(B, N, self.num_heads, C // self.num_heads).permute(0, 2, 1, 3)
        kv = self.kv(encoder_out).reshape(B, -1, 2, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)

        # k, v (b, heads, n/R, c/heads)
        key, value = kv[0], kv[1]
        # print(key.shape, value.shape, query.shape)
        # Apply attention on all the projected vectors in batch.
        d_k = query.size(-1)
        scores = torch.matmul(query, key.transpose(-2, -1)) \
                 / math.sqrt(d_k)
        attn = scores.softmax(dim=-1)
        # x (b, heads, n, n/R) * (b, heads, n/R, c/heads) -> (b, heads, n, c/heads)
        attention_weighted_encoding = (attn @ value).transpose(1, 2).reshape(B, N, C).sum(dim=1)
        # x (b, n, heads, c/heads) -> (b, n, c)

        scores = scores.transpose(1, 2).reshape(B, N, 784)
        att = self.full_att(scores).squeeze(2)  # (batch_size, num_pixels)
        alpha = self.softmax(att)  # (batch_size, num_pixels)

        return attention_weighted_encoding, alpha


class DecoderWithAttention(nn.Module):
    """
    Decoder.
    """

    def __init__(self, attention_dim, embed_dim, decoder_dim, vocab_size, encoder_dim=3024, dropout=0.5):
        """
        :param attention_dim: size of attention network
        :param embed_dim: embedding size
        :param decoder_dim: size of decoder's RNN
        :param vocab_size: size of vocabulary
        :param encoder_dim: feature size of encoded images
        :param dropout: dropout
        """
        super(DecoderWithAttention, self).__init__()

        self.encoder_dim = encoder_dim
        self.attention_dim = attention_dim
        self.embed_dim = embed_dim
        self.decoder_dim = decoder_dim
        self.vocab_size = vocab_size
        self.dropout = dropout

        self.attention1 = Attention1(encoder_dim, decoder_dim, attention_dim)  # attention network
        self.attention2 = Attention2(encoder_dim, decoder_dim, attention_dim)  # attention network

        self.embedding = nn.Embedding(vocab_size, embed_dim)  # embedding layer
        self.dropout = nn.Dropout(p=self.dropout)
        self.decode_step = nn.GRUCell(embed_dim + attention_dim, decoder_dim, bias=True)  # decoding LSTMCell
        self.init_h = nn.Linear(encoder_dim, decoder_dim)  # linear layer to find initial hidden state of LSTMCell
        self.init_c = nn.Linear(encoder_dim, decoder_dim)  # linear layer to find initial cell state of LSTMCell
        self.f_beta = nn.Linear(decoder_dim, attention_dim)  # linear layer to create a sigmoid-activated gate
        self.sigmoid = nn.Sigmoid()
        self.fc = nn.Linear(decoder_dim, vocab_size)  # linear layer to find scores over vocabulary
        # self.fc0 = nn.Linear(decoder_dim*2, vocab_size)  # linear layer to find scores over vocabulary
        self.init_weights()  # initialize some layers with the uniform distribution
        self.emb = nn.Linear(decoder_dim, decoder_dim)

    def init_weights(self):
        """
        Initializes some parameters with values from the uniform distribution, for easier convergence.
        """
        self.embedding.weight.data.uniform_(-0.1, 0.1)
        self.fc.bias.data.fill_(0)
        self.fc.weight.data.uniform_(-0.1, 0.1)

    def load_pretrained_embeddings(self, embeddings):
        """
        Loads embedding layer with pre-trained embeddings.

        :param embeddings: pre-trained embeddings
        """
        self.embedding.weight = nn.Parameter(embeddings)

    def fine_tune_embeddings(self, fine_tune=True):
        """
        Allow fine-tuning of embedding layer? (Only makes sense to not-allow if using pre-trained embeddings).

        :param fine_tune: Allow?
        """
        for p in self.embedding.parameters():
            p.requires_grad = fine_tune

    def init_hidden_state(self, encoder_out):
        """
        Creates the initial hidden and cell states for the decoder's LSTM based on the encoded images.

        :param encoder_out: encoded images, a tensor of dimension (batch_size, num_pixels, encoder_dim)
        :return: hidden state, cell state
        """
        mean_encoder_out = encoder_out.mean(dim=1)
        h = self.init_h(mean_encoder_out)  # (batch_size, decoder_dim)
        c = self.init_c(mean_encoder_out)
        return h, c

    def forward(self, encoder_out, encoded_captions, caption_lengths):
        """
        Forward propagation.

        :param encoder_out: encoded images, a tensor of dimension (batch_size, enc_image_size, enc_image_size, encoder_dim)
        :param encoded_captions: encoded captions, a tensor of dimension (batch_size, max_caption_length)
        :param caption_lengths: caption lengths, a tensor of dimension (batch_size, 1)
        :return: scores for vocabulary, sorted encoded captions, decode lengths, weights, sort indices
        """

        batch_size = encoder_out.size(0)
        encoder_dim = encoder_out.size(-1)
        vocab_size = self.vocab_size

        # Flatten image
        encoder_out = encoder_out.view(batch_size, -1, encoder_dim)  # (batch_size, num_pixels, encoder_dim)
        num_pixels = encoder_out.size(1)

        # Sort input data by decreasing lengths; why? apparent below
        caption_lengths, sort_ind = caption_lengths.squeeze(1).sort(dim=0, descending=True)
        encoder_out = encoder_out[sort_ind]
        encoded_captions = encoded_captions[sort_ind]

        # Embedding
        embeddings = self.embedding(encoded_captions)  # (batch_size, max_caption_length, embed_dim)

        # Initialize LSTM state
        h, c = self.init_hidden_state(encoder_out)  # (batch_size, decoder_dim)
        h0, c0 = self.init_hidden_state(encoder_out)  # (batch_size, decoder_dim)
        h1, c1 = self.init_hidden_state(encoder_out)  # (batch_size, decoder_dim)
        h2, c2 = self.init_hidden_state(encoder_out)  # (batch_size, decoder_dim)
        # We won't decode at the <end> position, since we've finished generating as soon as we generate <end>
        # So, decoding lengths are actual lengths - 1
        decode_lengths = (caption_lengths - 1).tolist()

        # Create tensors to hold word predicion scores and alphas
        predictions = torch.zeros(batch_size, max(decode_lengths), vocab_size).to(device)
        alphas = torch.zeros(batch_size, max(decode_lengths), num_pixels).to(device)


        for t in range(max(decode_lengths)):
            batch_size_t = sum([l > t for l in decode_lengths])


            attention_weighted_encoding0, alpha = self.attention1(encoder_out[:batch_size_t], h0[:batch_size_t])
            gate = self.sigmoid(self.f_beta(h0[:batch_size_t]))  # gating scalar, (batch_size_t, encoder_dim)
            # print(gate.shape, attention_weighted_encoding0.shape)
            attention_weighted_encoding0 = gate * attention_weighted_encoding0

            h0 = self.decode_step(
                torch.cat([embeddings[:batch_size_t, t, :], attention_weighted_encoding0], dim=1),
                h0[:batch_size_t])  # (batch_size_t, decoder_dim)

            # h0, c0 = self.decode_step(
            #     torch.cat([embeddings[:batch_size_t, t, :], attention_weighted_encoding0], dim=1),
            #     (h0[:batch_size_t], c0[:batch_size_t]))  # (batch_size_t, decoder_dim)



            # attention_weighted_encoding1, alpha = self.attention1(encoder_out[:batch_size_t],h1[:batch_size_t])
            # gate = self.sigmoid(self.f_beta(h0[:batch_size_t]))  # gating scalar, (batch_size_t, encoder_dim)
            # attention_weighted_encoding1 = gate * attention_weighted_encoding1
            #
            # h1, c1 = self.decode_step(
            #     torch.cat([h0[:batch_size_t], attention_weighted_encoding1], dim=1),
            #     (h1[:batch_size_t], c1[:batch_size_t]))  # (batch_size_t, decoder_dim)


            # attention_weighted_encoding2, alpha = self.attention1(encoder_out[:batch_size_t], h2[:batch_size_t])
            # gate = self.sigmoid(self.f_beta(h1[:batch_size_t]))  # gating scalar, (batch_size_t, encoder_dim)
            # attention_weighted_encoding2 = gate * attention_weighted_encoding2
            #
            # h2, c2 = self.decode_step(
            #     torch.cat([h1[:batch_size_t], attention_weighted_encoding2], dim=1),
            #     (h2[:batch_size_t], c2[:batch_size_t]))  # (batch_size_t, decoder_dim)
            # h=torch.cat([h0, h1], dim=1)



            preds = self.fc(self.dropout(h0))  # (batch_size_t, vocab_size)
            predictions[:batch_size_t, t, :] = preds
            alphas[:batch_size_t, t, :] = alpha



        return predictions, encoded_captions, decode_lengths, alphas, sort_ind
